//! The data sheet: what each statement puts into SRAM, and what is refused at which line.
use serde_json::{json, Value};
use tsp_iss_web::data::Sheet;
use tsp_iss_web::{assemble, check, run, Assembled, Request};

const PROGRAM: &str = "\
.arch opentsp-tsa
.profile mini
.extern x, slice=4, addr=0x10, size=0x1
.extern wide, slice=5, addr=0x20, size=0x4
.section text
";

fn program() -> Assembled {
    assemble(PROGRAM, None).unwrap()
}

fn words(text: &str) -> Vec<(u8, u32, Vec<u8>)> {
    let s = Sheet::parse(text, &program()).unwrap();
    s.words.into_iter().map(|w| (w.slice, w.addr, w.bytes)).collect()
}

fn refusal(text: &str) -> (Option<usize>, String) {
    let p = Sheet::parse(text, &program()).unwrap_err();
    assert_eq!(p.place, "data");
    (p.line, p.message)
}

#[test]
fn values_fill_the_target() {
    assert_eq!(words("x = i8 3"), [(4, 0x10, vec![3; 16])]);
    assert_eq!(words("x = i8 1 -2 ; a pattern")[0].2, [1, 0xfe].repeat(8));
    assert_eq!(words("44:0x9 = u8 ramp 250 1")[0].2, (0..16).map(|k| 250u8.wrapping_add(k)).collect::<Vec<_>>());
    assert_eq!(words("44:9 = hex 01 0203")[0], (44, 9, [vec![1, 2, 3], vec![0; 13]].concat()));
}

#[test]
fn a_wide_element_is_split_into_byte_planes() {
    let w = words("wide = i32 0x01020304 -1");
    assert_eq!(w.iter().map(|w| (w.0, w.1)).collect::<Vec<_>>(), [(5, 0x20), (5, 0x21), (5, 0x22), (5, 0x23)]);
    assert_eq!(w.iter().map(|w| w.2[0]).collect::<Vec<_>>(), [4, 3, 2, 1]);
    assert!(w.iter().all(|w| w.2[1] == 0xff));
    // two vectors of two planes each, vector after vector
    let w = words("wide = u16 ramp 0x100 1");
    assert_eq!((w[0].2[0], w[1].2[0], w[2].2[0], w[3].2[0]), (0, 1, 16, 1));
    // 1.0 is 3c00 in binary16 and 3f800000 in binary32
    let w = words("0:0 1:0 = f16 1");
    assert_eq!((w[0].2[0], w[1].2[0]), (0, 0x3c));
    let w = words("0:0 1:0 2:0 3:0 = f32 1");
    assert_eq!(w.iter().map(|w| w.2[0]).collect::<Vec<_>>(), [0, 0, 0x80, 0x3f]);
}

#[test]
fn random_values_repeat_with_their_seed() {
    assert_eq!(words("x = i8 random 7"), words("x = i8 random 7"));
    assert_ne!(words("x = i8 random 7"), words("x = i8 random 8"));
}

#[test]
fn what_is_shown_reads_back_as_written() {
    let r = Request::new(
        PROGRAM,
        "wide = i32 -5 70000\nshow wide as i32\nexpect wide = i32 -5 70000\nx = f16 0.5\n"
            .replace("x = f16", "8:0 8:1 = f16")
            + "show 8:0 8:1 as f16\nexpect 8:0 8:1 = f16 0.25",
    );
    let s = run(&r, &mut |_| {}).unwrap().summary;
    let values = |k: usize| s["results"][k]["values"].as_array().unwrap()[..2].to_vec();
    assert_eq!(values(0), [json!("-5"), json!("70000")]);
    assert_eq!(values(2), [json!("0.5"), json!("0.5")]);
    assert_eq!((&s["results"][1]["ok"], &s["results"][3]["ok"]), (&json!(true), &json!(false)));
    assert_eq!(s["expectations_met"], json!(false));
}

#[test]
fn a_bad_statement_is_refused_at_its_line() {
    for (text, line, part) in [
        ("x = i8 1\n\nnope = i8 1", 3, "neither an extern"),
        ("x = i8 128", 1, "outside -128..127"),
        ("x = u8 -1", 1, "outside 0..255"),
        ("x = i9 1", 1, "unknown type"),
        ("x = i16 1", 1, "whole vectors"),
        ("x = hex 123", 1, "even number"),
        ("x = hex zz", 1, "not two hex digits"),
        ("x = hex +f", 1, "not two hex digits"),
        ("x = i8", 1, "no values"),
        ("88:0 = i8 1", 1, "88:0"),
        ("0:256 = i8 1", 1, "0:256"),
        ("show x as float", 1, "unknown type"),
        ("x", 1, "expected"),
        ("x = i8 \u{e9}", 1, "not a value"),
        ("x = hex \u{e9}\u{e9}", 1, "hex"),
    ] {
        let (at, message) = refusal(text);
        assert_eq!(at, Some(line), "{text:?}: {message}");
        assert!(message.contains(part), "{text:?}: {message}");
    }
}

#[test]
fn problems_say_where_they_are() {
    let error = |source: &str, data: &str, config: Option<&str>| -> Value {
        check(&Request { config: config.map(str::to_string), ..Request::new(source, data) })["error"].clone()
    };
    let e = error(PROGRAM, "x = i8 1\nH dma zz 1", None);
    assert_eq!((&e["place"], &e["line"]), (&json!("data"), &json!(2)));
    let e = error(&format!("{PROGRAM}bundle @cycle=0 {{\n  MEM[4]: reed x\n}}\n"), "", None);
    assert_eq!((&e["place"], &e["line"]), (&json!("program"), &json!(7)));
    let e = error(&PROGRAM.replace("mini", "other"), "", None);
    assert_eq!((&e["code"], &e["line"]), (&json!("OTS-E-ASM-003"), &json!(2)));
    let e = error(PROGRAM, "", Some("{}"));
    assert_eq!(e["place"], json!("profile"));
    assert_eq!(check(&Request::new(PROGRAM, "x = i8 1"))["ok"], json!(true));
}

/// An edited profile changes the machine: with a slower VXM the sum is not there when the write reads it.
#[test]
fn an_edited_profile_is_the_one_that_runs() {
    let source = format!(
        "{PROGRAM}bundle @cycle=0 {{\n  MEM[4]: read x, E:0, 0x0\n}}\nbundle @cycle=7 {{\n  VXM[0]: add.i8 E:8, E:0, E:0\n}}\n\
         bundle @cycle=15 {{\n  MEM[44]: write 0x9, E:8, 0x0\n}}\n"
    );
    let mini = String::from_utf8(assemble(PROGRAM, None).unwrap().profile.bytes().to_vec()).unwrap();
    let mut slow: Value = serde_json::from_str(&mini).unwrap();
    slow["timing"]["vxm"]["d_func"] = json!(6);
    let mut r = Request::new(source, "x = i8 3\nexpect 44:9 = i8 6");
    for (config, met, count) in [(None, true, 0), (Some(mini), true, 0), (Some(slow.to_string()), false, 1)] {
        r.config = config;
        let s = run(&r, &mut |_| {}).unwrap().summary;
        assert_eq!((&s["expectations_met"], &s["diagnostic_count"]), (&json!(met), &json!(count)));
    }
}
