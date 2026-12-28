//! Every program case of `tests/programs` through the browser simulator's entry point: its golden words, diagnostics,
//! lints and host vectors, and the output of the reference-compatible harness, byte for byte, on the same input.
use serde_json::{json, Value};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use tsp_iss_web::record::{Limits, NONE};
use tsp_iss_web::{open, run, Outcome, Problem, Request};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..").canonicalize().unwrap()
}

fn cases() -> Vec<PathBuf> {
    let mut out = Vec::new();
    for dir in std::fs::read_dir(root().join("tests/programs")).unwrap() {
        let dir = dir.unwrap().path();
        if dir.is_dir() {
            out.extend(std::fs::read_dir(dir).unwrap().map(|f| f.unwrap().path()));
        }
    }
    out.retain(|p| p.to_str().unwrap().ends_with(".case.json"));
    out.sort();
    out
}

struct Case {
    json: Value,
    request: Request,
    config: PathBuf,
}

fn load(path: &Path) -> Case {
    let text = std::fs::read_to_string(path).unwrap();
    let json: Value = serde_json::from_str(&text).unwrap();
    let dir = path.parent().unwrap();
    let source = std::fs::read_to_string(dir.join(json["program"].as_str().unwrap())).unwrap();
    let project = open::case(&text, &source, &|f| std::fs::read(dir.join(f)).ok()).unwrap();
    let profile = json["profile"].as_str().unwrap();
    let config = root().join(format!("opentsp-arch-spec/config/{profile}.json"));
    let mut request = Request::new(project.source, project.data);
    if !matches!(profile, "ref" | "mini") {
        request.config = Some(std::fs::read_to_string(&config).unwrap());
    }
    request.max_cycles = json["budget"]["cycles"].as_u64().unwrap_or(1 << 20);
    request.trace = true;
    Case { json, request, config }
}

fn go(r: &Request) -> Result<Outcome, Problem> {
    run(r, &mut |_| {})
}

/// The cases on all cores; `f` returns what is wrong with one.
fn for_all(f: impl Fn(&Case) -> Result<(), String> + Sync) -> usize {
    let paths = cases();
    let next = AtomicUsize::new(0);
    let wrong = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(1, |n| n.get()) {
            s.spawn(|| {
                while let Some(p) = paths.get(next.fetch_add(1, Ordering::Relaxed)) {
                    if let Err(m) = f(&load(p)) {
                        wrong.lock().unwrap().push(format!("{}: {m}", p.display()));
                    }
                }
            });
        }
    });
    let wrong = wrong.into_inner().unwrap();
    assert!(wrong.is_empty(), "{} cases:\n{}", wrong.len(), wrong.join("\n"));
    paths.len()
}

fn check(what: &str, got: Value, want: &Value) -> Result<(), String> {
    if got != *want {
        let cut = |v: &Value| v.to_string().chars().take(400).collect::<String>();
        return Err(format!("{what}: got {}, want {}", cut(&got), cut(want)));
    }
    Ok(())
}

#[test]
fn every_case_gives_its_golden_results() {
    let n = for_all(|c| {
        let expect = &c.json["expect"];
        let done = go(&c.request);
        if let Some(code) = expect["asm_error"].as_str() {
            return match done {
                Err(p) if p.code == Some(code) => Ok(()),
                Err(p) => Err(format!("refused with {p:?}, not {code}")),
                Ok(_) => Err(format!("not refused with {code}")),
            };
        }
        let done = done.map_err(|p| format!("{p:?}"))?;
        let s = &done.summary;
        check("error", s["error"].clone(), &Value::Null)?;
        let codes: Vec<&Value> = s["warnings"].as_array().unwrap().iter().map(|w| &w["code"]).collect();
        check("warnings", json!(codes), &expect["asm_warnings"])?;
        let events = |rows: &[Value]| -> Value {
            rows.iter().map(|d| json!({"cycle": d["cycle"], "queue": d["queue"], "code": d["code"]})).collect()
        };
        check("diagnostics", events(done.recording.diagnostics()), &expect["diagnostics"])?;
        if let Some(lints) = expect["lints"].as_array() {
            let got: Vec<Value> =
                done.recording.lints().iter().map(|l| json!([l["cycle"], l["queue"], l["code"]])).collect();
            check("lints", json!(got), &json!(lints))?;
        }
        if !expect["words"].as_object().unwrap().is_empty() {
            check("golden words", s["expectations_met"].clone(), &json!(true))?;
        }
        if let Some(want) = expect.get("egress") {
            let got: Vec<&Value> = s["egress"].as_array().unwrap().iter().map(|e| &e["hex"]).collect();
            check("egress", json!(got), want)?;
        }
        Ok(())
    });
    assert!(n >= 200, "only {n} cases found");
}

#[test]
fn the_output_is_that_of_the_harness() {
    for_all(|c| {
        let Ok(done) = go(&c.request) else { return Ok(()) };
        let budget = c.request.max_cycles.to_string();
        let args =
            [c.config.as_os_str(), "--trace".as_ref(), "--lint".as_ref(), "--max-cycles".as_ref(), budget.as_ref()];
        let args: Vec<OsString> = args.map(OsString::from).to_vec();
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let code = tsp_iss::harness::main_with(&args, &mut done.input.as_bytes(), &mut out, &mut err);
        if code != 0 {
            return Err(format!("the harness exits {code}: {}", String::from_utf8_lossy(&err)));
        }
        if out != done.output {
            let (a, b) = (String::from_utf8_lossy(&out), String::from_utf8_lossy(&done.output));
            let diff = a.lines().zip(b.lines()).position(|(x, y)| x != y);
            return Err(format!(
                "differs from the harness at line {diff:?} ({} and {} bytes)",
                out.len(),
                done.output.len()
            ));
        }
        Ok(())
    });
}

/// The instruction shown at a cycle is the one written on the source line it is attributed to.
#[test]
fn an_executed_instruction_names_its_source_line() {
    let known = AtomicUsize::new(0);
    for_all(|c| {
        let Ok(done) = go(&c.request) else { return Ok(()) };
        let a = tsp_iss_web::assemble(&c.request.source, c.request.config.as_deref()).map_err(|p| p.message)?;
        let fetches = done.recording.texts().iter().any(|t| t.starts_with("ifetch"));
        for row in done.recording.exec_rows() {
            if row[4] == NONE {
                if fetches {
                    continue; // text that is not in the source
                }
                return Err(format!("cycle {} queue {}: no source line", row[0], row[2]));
            }
            known.fetch_add(1, Ordering::Relaxed);
            let k = a.lines.iter().position(|&l| l == row[4] as usize).ok_or("a line without an instruction")?;
            let record = &a.program.records[k];
            let units = ots_format::text::word_units(record.word).len() as u8;
            let text = ots_isa::render(&a.isa.decode_word(record.word, units).unwrap());
            let shown = &done.recording.texts()[row[3] as usize];
            if u32::from(record.queue) != row[2] || text != *shown {
                return Err(format!("cycle {} queue {}: {shown} is not line {}: {text}", row[0], row[2], row[4]));
            }
        }
        Ok(())
    });
    assert!(known.into_inner() > 10_000);
}

fn vec_add() -> Case {
    load(&root().join("tests/programs/basic/vec_add.mini.case.json"))
}

#[test]
fn a_wrong_expectation_is_reported() {
    let mut c = vec_add();
    let last = c.request.data.rfind("cc95").unwrap();
    c.request.data.replace_range(last..last + 2, "cd");
    let s = go(&c.request).unwrap().summary;
    assert_eq!(s["expectations_met"], json!(false));
    assert_eq!(s["results"][0]["first_wrong"], json!(0));
}

#[test]
fn a_late_read_is_diagnosed_on_its_line() {
    let mut c = vec_add();
    c.request.source = c.request.source.replace("@cycle=7 ", "@cycle=8 ");
    let done = go(&c.request).unwrap();
    let d = &done.recording.diagnostics()[0];
    assert_eq!(d["code"], json!("OTS-E-TIM-001"));
    let line = d["line"].as_u64().unwrap() as usize;
    assert!(c.request.source.lines().nth(line - 1).unwrap().contains("add.i8"));
}

/// A recording that is full ends; the run and its output do not change.
#[test]
fn a_full_recording_does_not_change_the_run() {
    let mut c = load(&root().join("tests/programs/mxm/matmul_i8.mini.case.json"));
    let whole = go(&c.request).unwrap();
    assert_eq!(whole.recording.truncated_at(), None);
    for limits in [Limits { events: 40, ..Limits::default() }, Limits { bytes: 640, ..Limits::default() }] {
        c.request.limits = limits;
        let part = go(&c.request).unwrap();
        assert!(part.recording.truncated_at().is_some());
        assert!(part.recording.exec_rows().count() < whole.recording.exec_rows().count());
        assert_eq!(part.output, whole.output);
        assert_eq!(part.summary["results"], whole.summary["results"]);
    }
}

#[test]
fn a_run_stops_at_its_budget() {
    let mut c = vec_add();
    c.request.max_cycles = 10;
    let s = go(&c.request).unwrap().summary;
    assert_eq!((&s["error"]["kind"], &s["error"]["exit"]), (&json!("budget"), &json!(3)));
}

/// An object opens as a program that assembles to the same object, and its weights as data that gives the same result.
#[test]
fn an_object_and_its_weights_open_as_text() {
    let c = vec_add();
    let a = tsp_iss_web::assemble(&c.request.source, None).unwrap();
    let tensor = |name: &str| {
        let hex = c.json["weights"][name]["hex"].as_str().unwrap();
        let word = (0..hex.len() / 2).map(|k| u8::from_str_radix(&hex[2 * k..2 * k + 2], 16).unwrap()).collect();
        ots_format::weights::TensorIn { name: name.into(), dtype: Some("i8".into()), words: vec![word] }
    };
    let package = ots_format::write_weights(&a.profile, &[tensor("x"), tensor("y")]).unwrap();
    let p = open::object(&a.object(), std::slice::from_ref(&package)).unwrap();
    assert_eq!(tsp_iss_web::assemble(&p.source, None).unwrap().object(), a.object());
    assert_eq!(open::weights(&package).unwrap(), p.data);
    let expect = c.request.data.lines().last().unwrap();
    let written = go(&Request::new(p.source.clone(), format!("{}{expect}\n", p.data))).unwrap();
    assert_eq!(written.summary["expectations_met"], json!(true));

    // the package beside a sheet that only checks: the same run, and the same input for the native simulator
    let attached = Request { weights: vec![package.clone()], ..Request::new(p.source.clone(), expect) };
    let done = go(&attached).unwrap();
    assert_eq!((done.summary["expectations_met"].clone(), done.input), (json!(true), written.input));
    // a line of the sheet wins over the package
    let other = go(&Request { data: format!("x = i8 0\n{expect}"), ..attached.clone() }).unwrap();
    assert_eq!(other.summary["expectations_met"], json!(false));
    // a package that is given twice, of another size or damaged is refused as data
    let short = p.source.replace("size=0x1", "size=0x2");
    assert_ne!(short, p.source);
    for (source, weights) in [
        (&p.source, vec![package.clone(), package.clone()]),
        (&short, vec![package.clone()]),
        (&p.source, vec![package[..package.len() - 1].to_vec()]),
    ] {
        let refused = go(&Request { weights, ..Request::new(source.clone(), expect) }).err().unwrap();
        assert_eq!(refused.place, "data", "{refused:?}");
    }
}

/// The first and the last report of the progress mark the simulation, however short it is.
#[test]
fn the_progress_starts_and_ends_the_run() {
    let mut seen = Vec::new();
    let done = tsp_iss_web::run(&vec_add().request, &mut |c| seen.push(c)).unwrap();
    assert_eq!(seen, [0, done.recording.last_cycle().unwrap()]);
}
