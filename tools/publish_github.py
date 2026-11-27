"""Publish the prepared project from an interactive Windows terminal."""
import argparse
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "JINWEI-1031/mnist-numpy-lab"
URL = "https://github.com/" + REPOSITORY


def run(args, *, env=None, capture=True, input=None, check=True):
    result = subprocess.run(args, cwd=ROOT, env=env, input=input, text=True,
                            encoding="utf-8", capture_output=capture)
    if check and result.returncode:
        # Never print credential-helper output or an authentication token.
        raise RuntimeError("Command failed: " + args[0] + " " + args[1])
    return result


def git(*args, **kwargs):
    return run(["git", "-c", "http.sslVerify=true", *args], **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    gh = shutil.which("gh")
    bundled = ROOT.parent / "github-cli-runtime/gh.exe"
    if not gh and bundled.is_file():
        gh = str(bundled)
    if not gh:
        raise RuntimeError("Install GitHub CLI from https://cli.github.com/ first.")
    if git("status", "--porcelain").stdout.strip():
        raise RuntimeError("Commit or review local changes before publishing.")
    tree = git("rev-parse", "HEAD^{tree}").stdout.strip()
    index = git("ls-tree", "-r", "--name-only", "HEAD").stdout.splitlines()
    print("Prepared:", len(index), "files; tree", tree, flush=True)
    if args.check_only:
        print("Ready. No authentication or upload performed.")
        return

    env = dict(os.environ, GIT_SSL_NO_VERIFY="false")
    # Let the official CLI use this interactive user's normal credential store.
    # No password, OAuth token, or device-code secret is embedded in this script.
    status = run([gh, "auth", "status", "--hostname", "github.com"], env=env, check=False)
    if status.returncode:
        print("Complete the GitHub sign-in shown below; publication then resumes.", flush=True)
        run([gh, "auth", "login", "--hostname", "github.com", "--git-protocol", "https", "--web"], env=env, capture=False)
    login = run([gh, "api", "user", "--jq", ".login"], env=env).stdout.strip()
    if login.lower() != "jinwei-1031":
        raise RuntimeError("Sign in as JINWEI-1031 before publishing.")
    metadata = json.loads(run([gh, "api", "repos/" + REPOSITORY], env=env).stdout)
    if metadata["private"]:
        raise RuntimeError("Expected the public repository supplied by the owner.")

    clone_url = URL + ".git"
    origin = git("remote", "get-url", "origin", check=False)
    if origin.returncode:
        git("remote", "add", "origin", clone_url)
    elif origin.stdout.strip() != clone_url:
        raise RuntimeError("Local origin differs from the supplied repository.")
    git("fetch", "--no-tags", "origin", "refs/heads/main:refs/remotes/origin/main", env=env)
    local_head = git("rev-parse", "HEAD").stdout.strip()
    remote_head = git("rev-parse", "refs/remotes/origin/main").stdout.strip()
    if git("merge-base", "--is-ancestor", remote_head, local_head, check=False).returncode:
        remote_files = git("ls-tree", "-r", "--name-only", remote_head).stdout.splitlines()
        if remote_files != ["README.md"]:
            raise RuntimeError("Remote has additional work. Stopped without changing it.")
        # Preserve both the owner's initial commit and the prepared local history.
        merged = git("commit-tree", tree, "-p", remote_head, "-p", local_head,
                     input="Publish organized NumPy MNIST experiments and models\n").stdout.strip()
        git("update-ref", "refs/heads/main", merged, local_head)
    expected_head = git("rev-parse", "HEAD").stdout.strip()

    credential = run([gh, "auth", "token", "--hostname", "github.com"], env=env).stdout.strip()
    if not credential:
        raise RuntimeError("GitHub CLI did not return a usable credential.")
    with tempfile.TemporaryDirectory(prefix="mnist-git-auth-") as temp:
        temp = Path(temp)
        helper = temp / "askpass.py"
        helper.write_text('import os,sys\nprint(os.environ["MNIST_PUSH_LOGIN"] if "username" in " ".join(sys.argv[1:]).lower() else os.environ["MNIST_PUSH_TOKEN"])\n', encoding="utf-8")
        command = temp / "askpass.cmd"
        command.write_text('@echo off\r\n"' + sys.executable + '" "' + str(helper) + '" %*\r\n', encoding="utf-8")
        push_env = dict(env, GIT_ASKPASS=str(command), GIT_TERMINAL_PROMPT="0",
                        MNIST_PUSH_LOGIN=login, MNIST_PUSH_TOKEN=credential)
        # Supply authentication in this Git process only, avoiding an interactive helper.
        config_index = int(push_env.get("GIT_CONFIG_COUNT", "0"))
        push_env["GIT_CONFIG_COUNT"] = str(config_index + 1)
        push_env[f"GIT_CONFIG_KEY_{config_index}"] = "http." + clone_url + ".extraHeader"
        basic = base64.b64encode((login + ":" + credential).encode()).decode()
        push_env[f"GIT_CONFIG_VALUE_{config_index}"] = "Authorization: Basic " + basic
        print("Uploading project to " + URL, flush=True)
        git("-c", "credential.helper=", "push", "--progress", "--set-upstream", "origin", "main", env=push_env, capture=False)
    credential = None
    actual_head = git("ls-remote", "origin", "refs/heads/main", env=env).stdout.split()[0]
    if actual_head != expected_head:
        raise RuntimeError("Remote commit verification failed.")
    remote_tree = json.loads(run([gh, "api", "repos/" + REPOSITORY + "/git/trees/" + tree + "?recursive=1"], env=env).stdout)
    actual = {item["path"]: item["sha"] for item in remote_tree["tree"] if item["type"] == "blob"}
    expected = {}
    for entry in subprocess.check_output(["git", "ls-tree", "-r", "-z", "HEAD"], cwd=ROOT).split(b"\0"):
        if entry:
            info, path = entry.split(b"\t", 1)
            expected[path.decode("utf-8")] = info.decode().split()[2]
    if remote_tree.get("truncated") or actual != expected:
        raise RuntimeError("Remote file inventory/hash verification failed.")
    result = dict(url=URL, public=True, branch="main", commit=expected_head,
                  tree=tree, files=len(actual), all_file_hashes_verified=True)
    (ROOT.parent / "mnist_publish_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Verified:", URL, "|", len(actual), "files", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("Publication stopped:", str(error), file=sys.stderr)
        raise SystemExit(1)
