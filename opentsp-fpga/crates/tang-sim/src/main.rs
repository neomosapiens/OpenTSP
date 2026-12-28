//! `tang-sim PROFILE PACKAGE [--late N] [--drop-writes] [--dump FILE] [--dump-kv FILE] [--stats FILE] COUNT TOKEN...`: run the prompt tokens, then generate greedily
//! until COUNT tokens or the end-of-text token. Prints the generated tokens and the totals. `--dump` writes the residual stream,
//! the matrix input and the results after every stage.
use std::io::Write;
use std::path::Path;
use tang_sim::Board;

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut next = |what: &str| args.next().ok_or(format!("missing {what}"));
    let (profile, package) = (next("PROFILE")?, next("PACKAGE")?);
    let number = |s: String| s.parse::<u64>().map_err(|e| format!("{s}: {e}"));
    let (mut late, mut drop_writes, mut dump) = (0, false, None);
    let (mut cache, mut stats) = (None, None);
    let count = loop {
        let a = next("COUNT")?;
        match a.as_str() {
            "--late" => late = number(next("cycles")?)?,
            "--drop-writes" => drop_writes = true,
            "--dump-kv" => cache = Some(next("FILE")?),
            "--stats" => {
                let path = next("FILE")?;
                stats = Some(std::fs::File::create(&path).map_err(|e| format!("{path}: {e}"))?);
            }
            "--dump" => {
                let path = next("FILE")?;
                dump = Some(std::fs::File::create(&path).map_err(|e| format!("{path}: {e}"))?);
            }
            _ => break number(a)?,
        }
    };
    let prompt = args.map(number).collect::<Result<Vec<_>, _>>()?;
    let (&last, before) = prompt.split_last().ok_or("missing TOKEN")?;
    let mut board = Board::new(Path::new(&profile), Path::new(&package))?;
    (board.fault.late, board.fault.drop_writes) = (late, drop_writes);
    let mut prev = board.totals;
    let mut after = |b: &Board, name: &str, layer: u64| -> Result<(), String> {
        if let Some(f) = &mut stats {
            let now = b.totals;
            let (cycles, read, written) = (now.cycles - prev.cycles, now.read - prev.read, now.written - prev.written);
            writeln!(f, "{name}\t{layer}\t{cycles}\t{read}\t{written}").map_err(|e| e.to_string())?;
            prev = now;
        }
        let Some(f) = &mut dump else { return Ok(()) };
        let mut bytes = format!("{name:12}{layer:4}").into_bytes();
        for slice in (0..12).chain(44..56) {
            for address in 0..256 {
                bytes.extend(b.sram(slice, address)?);
            }
        }
        f.write_all(&bytes).map_err(|e| e.to_string())
    };
    for (i, &t) in before.iter().enumerate() {
        board.token(t, i as u64, false, &mut after)?;
    }
    let (mut token, mut position, mut out) = (last, before.len() as u64, Vec::new());
    let at_prompt = board.totals;
    while (out.len() as u64) < count && position < board.positions {
        token = board.token(token, position, true, &mut after)?.ok_or("the program returned no token")?;
        position += 1;
        out.push(token);
        if token == board.end_token() {
            break;
        }
    }
    if let Some(path) = cache {
        std::fs::write(&path, board.cache()?).map_err(|e| format!("{path}: {e}"))?;
    }
    println!("tokens {}", out.iter().map(u64::to_string).collect::<Vec<_>>().join(" "));
    println!("prompt {at_prompt:?}");
    println!("total {:?}", board.totals);
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("tang-sim: {e}");
        std::process::exit(1);
    }
}
