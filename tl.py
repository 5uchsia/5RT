import ctypes, json, os, queue, sys, threading, time
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")
from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
import tkinter.font as tkf
import numpy as np
import onnxruntime
import mss
import requests
import pystray
from PIL import Image, ImageOps
from langdetect import detect_langs, DetectorFactory
from rapidocr import RapidOCR, OCRVersion, ModelType, LangDet, LangRec

Image.init()
ctypes.windll.shcore.SetProcessDpiAwareness(2)
DetectorFactory.seed = 0
u32 = ctypes.windll.user32

froze = getattr(sys, "frozen", False)
here = os.path.dirname(sys.executable if froze else os.path.abspath(__file__))
res = getattr(sys, "_MEIPASS", here)
cfg = {"ocr": "multi", "settle": 1.0, "fps": 4, "threads": 4, "target": "en"}
try:
    cfg.update(json.load(open(os.path.join(here, "cfg.json"), encoding="utf-8")))
except Exception:
    pass
tl = cfg["target"]
settle = cfg["settle"]


def mkocr():
    p = {
        "Global.log_level": "error",
        "Global.use_cls": False,
        "EngineConfig.onnxruntime.intra_op_num_threads": cfg["threads"],
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    }
    alt = {"korean": LangRec.KOREAN, "cyrillic": LangRec.CYRILLIC}
    if cfg["ocr"] in alt:
        p.update({
            "Det.ocr_version": OCRVersion.PPOCRV5, "Det.lang_type": LangDet.CH, "Det.model_type": ModelType.MOBILE,
            "Rec.ocr_version": OCRVersion.PPOCRV5, "Rec.lang_type": alt[cfg["ocr"]], "Rec.model_type": ModelType.MOBILE,
        })
        if froze:
            p["Global.model_root_dir"] = os.path.join(here, "models")
    return RapidOCR(params=p)


fcache = {}


def foreign(s):
    if s in fcache:
        return fcache[s]
    lt = [c for c in s if c.isalpha()]
    if len(lt) < 2:
        r = False
    elif any(ord(c) > 0x24F for c in lt):
        r = True
    elif len(lt) < 8:
        r = False
    else:
        try:
            r = detect_langs(s)[0].lang != "en"
        except Exception:
            r = False
    if len(fcache) > 20000:
        fcache.clear()
    fcache[s] = r
    return r


def gt(s):
    r = requests.get(
        "https://translate.googleapis.com/translate_a/single",
        params={"client": "gtx", "sl": "auto", "tl": tl, "dt": "t", "q": s},
        timeout=8,
    )
    r.raise_for_status()
    j = r.json()
    out = "".join(p[0] for p in j[0] if p and p[0])
    return j[2], out


cache, pend, fail = {}, set(), {}
pool = ThreadPoolExecutor(2)


def job(s):
    try:
        src, out = gt(s)
        same = src == tl or out.strip().lower() == s.strip().lower()
        cache[s] = "" if same else out
    except Exception:
        fail[s] = time.time()
    finally:
        pend.discard(s)


def want(s):
    if s in cache:
        return cache[s]
    if s not in pend and time.time() - fail.get(s, 0) > 10:
        if len(cache) > 5000:
            cache.clear()
        pend.add(s)
        pool.submit(job, s)
    return None


def read(ocr, img):
    r = ocr(img, return_word_box=True)
    if not r.txts:
        return []
    out = []
    wrs = r.word_results or ()
    for i, t in enumerate(r.txts):
        b = np.array(r.boxes[i])
        x0, y0 = b.min(0)
        x1, y1 = b.max(0)
        ws = []
        if i < len(wrs) and wrs[i]:
            for w in wrs[i]:
                if not w or w[2] is None:
                    continue
                wb = np.array(w[2])
                ws.append((w[0], float(wb[:, 0].min()), float(wb[:, 1].min()), float(wb[:, 0].max()), float(wb[:, 1].max())))
        out.append({"t": t, "box": (float(x0), float(y0), float(x1), float(y1)), "ws": ws})
    return out


class Ln:
    def __init__(s, l, now):
        s.t = l["t"]
        s.box = l["box"]
        s.born = s.since = s.grow = now
        s.same = 0
        s.ws = [[w[0], w[1], w[2], w[3], w[4], now] for w in l["ws"]]

    def upd(s, l, now):
        new = l["t"]
        if new != s.t:
            k = max(0, len(s.t) - 1)
            if len(new) > len(s.t) and new[:k] == s.t[:k]:
                s.grow = now
            s.since = now
            s.same = 0
            s.t = new
        else:
            s.same += 1
        s.box = l["box"]
        h = max(4.0, s.box[3] - s.box[1])
        used = set()
        nws = []
        for w in l["ws"]:
            xc = (w[1] + w[3]) / 2
            best, bd = None, h * 0.45
            for j, o in enumerate(s.ws):
                if j in used:
                    continue
                d = abs((o[1] + o[3]) / 2 - xc)
                if d < bd:
                    best, bd = j, d
            if best is not None and s.ws[best][0] == w[0]:
                used.add(best)
                nws.append([w[0], w[1], w[2], w[3], w[4], s.ws[best][5]])
            else:
                if best is not None:
                    used.add(best)
                nws.append([w[0], w[1], w[2], w[3], w[4], now])
        s.ws = nws

    def ready(s, now):
        if now - s.since >= settle and s.same >= 1:
            return [(s.t, s.box)]
        if now - s.grow < settle or now - s.born < settle * 2:
            return []
        sep = " " if " " in s.t.strip() else ""
        out, run = [], []
        for w in s.ws + [None]:
            if w is not None and now - w[5] >= settle:
                run.append(w)
                continue
            if run:
                txt = sep.join(x[0] for x in run).strip()
                if sum(c.isalpha() for c in txt) >= 2:
                    bx = (min(x[1] for x in run), min(x[2] for x in run), max(x[3] for x in run), max(x[4] for x in run))
                    out.append((txt, bx))
                run = []
        return out


def match(tr, l):
    a, b = tr.box, l["box"]
    vh = min(a[3], b[3]) - max(a[1], b[1])
    mh = min(a[3] - a[1], b[3] - b[1])
    if mh <= 0 or vh / mh < 0.5:
        return False
    hov = min(a[2], b[2]) - max(a[0], b[0])
    return hov > 0 or abs(a[0] - b[0]) < 2 * mh


class Work(threading.Thread):
    def __init__(s, out, mon):
        super().__init__(daemon=True)
        s.out = out
        s.mon = mon
        s.on = True
        s.ready = False
        s.quit = False

    def run(s):
        ocr = mkocr()
        s.ready = True
        tracks = []
        lines, prev, last = None, None, None
        with getattr(mss, "MSS", mss.mss)() as sct:
            while not s.quit:
                t0 = time.time()
                if not s.on:
                    tracks, lines, prev = [], None, None
                    if last != []:
                        last = []
                        s.out.put([])
                    time.sleep(0.1)
                    continue
                img = np.ascontiguousarray(np.array(sct.grab(s.mon))[:, :, :3])
                sm = img[::6, ::6]
                if lines is None or prev is None or not np.array_equal(sm, prev):
                    lines = read(ocr, img)
                prev = sm
                now = time.time()
                left = list(tracks)
                nt = []
                for l in lines:
                    hit = next((t for t in left if match(t, l)), None)
                    if hit:
                        left.remove(hit)
                        hit.upd(l, now)
                        nt.append(hit)
                    else:
                        nt.append(Ln(l, now))
                tracks = nt
                items = []
                for t in tracks:
                    for txt, bx in t.ready(now):
                        if foreign(txt):
                            r = want(txt)
                            if r:
                                items.append((bx, r))
                if items != last:
                    last = items
                    s.out.put(items)
                time.sleep(max(0.0, 1 / cfg["fps"] - (time.time() - t0)))


def style(win, extra):
    win.update_idletasks()
    h = u32.GetAncestor(win.winfo_id(), 2)
    ex = u32.GetWindowLongW(h, -20)
    u32.SetWindowLongW(h, -20, ex | extra)
    u32.SetWindowDisplayAffinity(h, 0x11)


class App:
    def __init__(s):
        with getattr(mss, "MSS", mss.mss)() as sct:
            s.mon = dict(sct.monitors[1])
        s.q = queue.Queue()
        s.w = Work(s.q, s.mon)
        s.w.start()

        s.root = tk.Tk()
        s.root.withdraw()

        key = "#ff00ff"
        s.ov = tk.Toplevel(s.root)
        s.ov.overrideredirect(True)
        s.ov.geometry(f"{s.mon['width']}x{s.mon['height']}+{s.mon['left']}+{s.mon['top']}")
        s.ov.configure(bg=key)
        s.ov.attributes("-transparentcolor", key)
        s.ov.attributes("-topmost", True)
        s.cv = tk.Canvas(s.ov, bg=key, highlightthickness=0)
        s.cv.pack(fill="both", expand=True)
        style(s.ov, 0x80000 | 0x20 | 0x80 | 0x08000000)
        s.fonts = []
        s.root.after(50, s.poll)
        s.root.after(2000, s.top)
        s.img = Image.open(os.path.join(res, "icon.png")).convert("RGBA")
        s.gimg = ImageOps.grayscale(s.img).convert("RGBA")
        s.gimg.putalpha(s.img.getchannel("A"))
        s.state = None
        s.tray = pystray.Icon("tl", s.img, "translator", pystray.Menu(
            pystray.MenuItem("on", s.flip, checked=lambda i: s.w.on, default=True),
            pystray.MenuItem("quit", lambda: s.root.after(0, s.bye)),
        ))
        s.tray.run_detached()

    def flip(s):
        if s.w.ready:
            s.w.on = not s.w.on

    def label(s):
        st = (s.w.ready, s.w.on)
        if st == s.state:
            return
        s.state = st
        s.tray.icon = s.img if s.w.on else s.gimg
        s.tray.title = "translator: " + ("loading" if not s.w.ready else "on" if s.w.on else "off")
        s.tray.update_menu()

    def top(s):
        s.ov.attributes("-topmost", True)
        s.root.after(2000, s.top)

    def poll(s):
        s.label()
        items = None
        while not s.q.empty():
            items = s.q.get()
        if items is not None:
            s.draw(items)
        s.root.after(50, s.poll)

    def draw(s, items):
        s.cv.delete("all")
        s.fonts = []
        W = s.mon["width"]
        for (x0, y0, x1, y1), txt in items:
            w, h = max(10, x1 - x0), max(10, y1 - y0)
            sz = max(9, int(h * 0.72))
            f = tkf.Font(family="Segoe UI", size=-sz)
            while sz > 9 and f.measure(txt) > w:
                sz -= 1
                f.configure(size=-sz)
            tw = min(max(w, f.measure(txt)), W - x0 - 4)
            t = s.cv.create_text(x0 + 2, (y0 + y1) / 2, text=txt, fill="white", font=f, anchor="w", width=tw)
            bb = s.cv.bbox(t)
            r = s.cv.create_rectangle(min(x0, bb[0] - 2), min(y0, bb[1] - 1), max(x1, bb[2] + 2), max(y1, bb[3] + 1), fill="black", outline="")
            s.cv.tag_lower(r, t)
            s.fonts.append(f)

    def bye(s):
        s.w.quit = True
        s.tray.stop()
        s.root.destroy()
        os._exit(0)


if __name__ == "__main__":
    App().root.mainloop()
