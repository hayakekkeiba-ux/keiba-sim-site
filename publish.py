"""サイト（site/ フォルダ）を GitHub に送る。Cloudflare Pages が GitHub の更新を見て自動で公開する。
live_runner.update_site() が配信・集計のたびに呼ぶ。手動: python site/publish.py
初回だけ git の push で GitHub のログイン画面（ブラウザ）が開くので、ユーザーがログインする。以後は記憶される。"""
import subprocess, sys, shutil, datetime as dt
from pathlib import Path
SITE = Path(__file__).resolve().parent
REMOTE = "https://github.com/hayakekkeiba-ux/keiba-sim-site.git"

def git(*args, check=True):
    cmd = ["git", "-c", "safe.directory=*", "-c", "core.autocrlf=false", "-c", "user.name=keiba-sim", "-c", "user.email=keiba-sim@users.noreply.github.com", "-C", str(SITE), *args]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and r.returncode != 0: raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()[:300]}")
    return r

def main():
    if shutil.which("git") is None:
        print("publish: git が見つかりません（winget install Git.Git で入れてください）"); return 1
    if not (SITE / ".git").exists():
        git("init", "-b", "main"); git("remote", "add", "origin", REMOTE)
        (SITE / ".gitignore").write_text("__pycache__/\n*.pyc\n", encoding="utf-8")
    git("add", "-A")
    if git("diff", "--cached", "--quiet", check=False).returncode != 0:
        git("commit", "-m", f"update {dt.datetime.now():%Y-%m-%d %H:%M}")
    else:
        print("publish: 新しい変更なし（未送信分があれば送る）")
    r = git("push", "-u", "origin", "main", check=False)
    if r.returncode != 0:
        print("publish: push 失敗:", r.stderr.strip()[:300]); return 1
    print("publish: GitHub へ送信しました"); return 0

if __name__ == "__main__":
    sys.exit(main())
