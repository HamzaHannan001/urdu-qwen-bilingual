"""Colab only: keep Google Drive from filling up with deleted training checkpoints.

Files deleted through the Colab Drive mount go to Drive's Trash and still count against the
storage quota. The Trainer replaces its ~6 GB checkpoint every `save_steps`, so a 15 GB Drive
fills up after a few saves. This starts a background thread in the notebook kernel that, every
few minutes, permanently deletes trashed folders named exactly `checkpoint-<number>` (and the
trashed files inside them). Nothing else in the Trash is touched.

    from train.drive_trash import start_purger
    start_purger()          # asks once for Google account access, then runs in the background
"""
import re
import threading
import time

CKPT = re.compile(r"checkpoint-\d+")
FOLDER = "application/vnd.google-apps.folder"


def _list(service, q):
    page, out = None, []
    while True:
        r = service.files().list(q=q, spaces="drive", fields="nextPageToken, files(id, name)",
                                 pageSize=200, pageToken=page).execute()
        out += r.get("files", [])
        page = r.get("nextPageToken")
        if not page:
            return out


def purge_once(service):
    """Permanently delete trashed checkpoint-N folders and their trashed contents. Returns #folders."""
    n = 0
    for f in _list(service, f"trashed = true and mimeType = '{FOLDER}' and name contains 'checkpoint-'"):
        if not CKPT.fullmatch(f["name"]):
            continue
        for child in _list(service, f"'{f['id']}' in parents and trashed = true"):
            service.files().delete(fileId=child["id"]).execute()
        service.files().delete(fileId=f["id"]).execute()
        n += 1
    return n


def start_purger(interval=300):
    if any(t.name == "drive-trash-purger" for t in threading.enumerate()):
        print("Drive trash purge is already running")
        return
    from google.colab import auth
    auth.authenticate_user()                      # one-time consent popup, must run in the kernel
    from googleapiclient.discovery import build
    service = build("drive", "v3", cache_discovery=False)
    print("checking Drive trash for deleted checkpoints:", purge_once(service), "folder(s) removed now")

    def loop():
        while True:
            time.sleep(interval)
            try:
                n = purge_once(service)
                if n:
                    print(f"[drive_trash] permanently deleted {n} trashed checkpoint folder(s)")
            except Exception as e:                # never let this kill the notebook
                print("[drive_trash] warning:", e)

    threading.Thread(target=loop, daemon=True, name="drive-trash-purger").start()
    print(f"background purge every {interval // 60} min is running")
