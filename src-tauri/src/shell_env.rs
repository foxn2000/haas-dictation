use std::process::Stdio;
use std::time::Duration;

/// Read an environment or shell variable from an interactive zsh login.
pub(crate) async fn read_login_shell_var(variable: &str) -> Option<String> {
    let mut command = tokio::process::Command::new("/bin/zsh");
    command
        // zsh's indirection reads the name from $1 without evaluating it as code.
        // Mark both ends to ignore output from the user's startup and exit files.
        .args([
            "-lic",
            r#"printf '__HAAS_ENV_BEGIN__%s__HAAS_ENV_END__' "${(P)1}""#,
            "haas-shell-env",
            variable,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let output = tokio::time::timeout(Duration::from_secs(5), command.output())
        .await
        .ok()?
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8(output.stdout).ok()?;
    let value = stdout.rsplit_once("__HAAS_ENV_BEGIN__")?.1;
    let value = value.split_once("__HAAS_ENV_END__")?.0.trim();
    (!value.is_empty()).then(|| value.to_string())
}
