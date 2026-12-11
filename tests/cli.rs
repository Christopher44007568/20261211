use std::io::Write;
use std::process::{Command, Stdio};

fn run_cli(input: &str) -> (String, String, i32) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_batch_modpow"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("binary built");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    (
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
        output.status.code().unwrap(),
    )
}

#[test]
fn cli_emits_stable_lines_for_success_and_each_error() {
    let input = "\
3 4 7
2 -1 4
9 3 0
7 0 13
3 -1 11
";
    let (stdout, stderr, code) = run_cli(input);
    assert_eq!(code, 0, "request failures are not process failures");

    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines,
        vec![
            "OK 4", // 3^4 mod 7
            "ERR NOT_INVERTIBLE not invertible: gcd(base, modulus) = 2 is greater than one",
            "ERR ZERO_MODULUS zero modulus: modular reduction by zero is undefined",
            "OK 1", // 7^0 mod 13
            "OK 4", // 3^-1 mod 11 = 4
        ]
    );

    assert!(stderr.contains("[report] total=5 ok=3 err=2"));
}

#[test]
fn cli_rejects_malformed_input() {
    let (stdout, _stderr, code) = run_cli("1 2\n");
    assert_ne!(code, 0);
    assert!(stdout.is_empty(), "no partial output on parse failure");
}

#[test]
fn cli_handles_large_operands_and_repetition() {
    // 1024-bit base repeated across lines; modulus chosen so results repeat.
    let big_base = "9".repeat(300);
    let line = format!("{big_base} 65537 1000000007");
    let input = format!("{line}\n{line}\n{line}\n");
    let (stdout, _stderr, code) = run_cli(&input);
    assert_eq!(code, 0);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0], lines[1]);
    assert_eq!(lines[1], lines[2]);
    assert!(lines[0].starts_with("OK "));
}
