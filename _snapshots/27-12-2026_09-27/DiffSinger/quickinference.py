# -*- coding: utf-8 -*-
"""
DELTA SYNTH — Quick Inference Studio v3.0.0 (quickinference.py)
ระบบทดสอบเรนเดอร์เสียงร้อง DiffSinger แบบรวดเร็ว รองรับทุกฮาร์ดแวร์ (CUDA, DirectML, ROCm, MPS, CPU+GPU Hybrid)
พร้อมหน้าต่างกว้างเต็มตา คำอธิบายภาษาไทย ตัวอย่างการกรอกข้อมูล และระบบวิเคราะห์ข้อผิดพลาดอัตโนมัติ
"""

import os
import sys
import json
import yaml
import threading
import subprocess
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
from PIL import Image, ImageTk

try:
    from ezlocalizr import ezlocalizr
except ImportError:
    ezlocalizr = None

try:
    import delta_core
except ImportError:
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("delta_core", os.path.join(os.path.abspath(os.path.dirname(__file__)), "delta_core.py"))
    delta_core = _ilu.module_from_spec(_spec)
    sys.modules["delta_core"] = delta_core
    _spec.loader.exec_module(delta_core)
from delta_core import (
    MAIN_PATH,
    APP_VERSION,
    LocalPathManager,
    HardwareAccelerator,
    ThaiErrorDiagnostics,
    safe_chdir,
    is_windows,
    is_linux,
    is_macos,
)

os.chdir(MAIN_PATH)
path_mgr = LocalPathManager(MAIN_PATH)
path_mgr.ensure_all_directories()
hw_mgr = HardwareAccelerator()
hw_info = hw_mgr.detect_all_hardware()

if os.path.exists(path_mgr.theme_file):
    try:
        ctk.set_default_color_theme(path_mgr.theme_file)
    except Exception:
        pass

conda_path = path_mgr.resolve_conda_path()
diffolder = path_mgr.diffsinger_dir
ckpts = path_mgr.diffsinger_ckpts_dir

guisettings = {
    "lang": "TH-th",
    "hardware_mode": "auto_hybrid",
}
if os.path.exists(path_mgr.guisettings_file):
    try:
        with open(path_mgr.guisettings_file, "r", encoding="utf-8") as c:
            loaded = yaml.safe_load(c)
            if isinstance(loaded, dict):
                guisettings.update(loaded)
    except Exception:
        pass

for font_file in ["RedHatDisplay-Regular.ttf", "MPLUS2-Regular.ttf", "NotoSansSC-Regular.ttf", "NotoSansTC-Regular.ttf"]:
    fp = os.path.join(path_mgr.assets_dir, font_file)
    if os.path.exists(fp):
        try:
            ctk.FontManager.load_font(fp)
        except Exception:
            pass

font_th = "Leelawadee UI" if is_windows() else ("Noto Sans Thai" if is_linux() else "SF Display")
font_en = "Red Hat Display"
font_jp = "M PLUS 2"
font_cn = "Noto Sans SC"
font_tw = "Noto Sans TC"

# Safe initialized global state variables (fixes NameError when buttons are clicked out of order)
varckptQ = ""
acockptQ = ""
dsinputQ = ""
dslocQ = ""
dsname2Q = ""
postvarQ = ""
postvardsQ = ""
renderedQ = ""
rendered_raw_path = ""

bre_status = False
ene_status = False
ten_status = False
voc_status = False

hasdur = False
haspitch = False
hastension = False
hasvoicing = False
hasenergy = False
hasbreathiness = False


class FallbackLocalizer:
    """ตัวจัดการภาษาสำรองหาก ezlocalizr ไม่พบคีย์"""
    def __init__(self, lang="TH-th", string_path="strings", default_lang="en_US"):
        self.lang = lang
        self.string_path = string_path
        self.default_lang = default_lang
        self.strings = {}
        self.default_strings = {}
        self.lang_list = ["TH-th", "en_US", "jp-JP", "zh-CN", "zh-TW", "es_ES", "pt-BR", "sv-SE", "tl_PH"]
        self.load_lang(lang)

    def load_lang(self, lang):
        self.lang = lang
        def_path = os.path.join(MAIN_PATH, self.string_path, f"{self.default_lang}.yaml")
        if os.path.exists(def_path):
            with open(def_path, "r", encoding="utf-8") as f:
                self.default_strings = yaml.safe_load(f) or {}
        target_path = os.path.join(MAIN_PATH, self.string_path, f"{lang}.yaml")
        if not os.path.exists(target_path) and lang.lower().startswith("th"):
            target_path = os.path.join(MAIN_PATH, "TH-th.yaml")
        if os.path.exists(target_path):
            with open(target_path, "r", encoding="utf-8") as f:
                self.strings = yaml.safe_load(f) or {}

    def __call__(self, key):
        return self.strings.get(key) or self.default_strings.get(key) or key


class QuickInferenceApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title(f"DELTA SYNTH — Quick Inference Studio v{APP_VERSION} (ระบบทดสอบเสียงร้อง AI)")
        self.geometry("1280x840")
        self.minsize(1024, 720)
        self.resizable(True, True)
        try:
            if is_windows():
                self.state("zoomed")
            elif is_linux():
                self.attributes("-zoomed", True)
        except Exception:
            pass

        self.lang_var = ctk.StringVar(value=guisettings.get("lang", "TH-th"))
        self.hw_mode_var = ctk.StringVar(value=guisettings.get("hardware_mode", "auto_hybrid"))
        self.L = FallbackLocalizer(language_or_code := self.lang_var.get())
        self._setup_fonts(language_or_code)

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self.grid_rowconfigure(2, weight=1)

        self._build_header()
        self._build_main_workspace()
        self._build_live_console()

    def _setup_fonts(self, lang_code: str):
        if lang_code.lower().startswith("th"):
            self.font = ctk.CTkFont(family=font_th, size=14)
            self.font_bold = ctk.CTkFont(family=font_th, size=15, weight="bold")
            self.font_title = ctk.CTkFont(family=font_th, size=20, weight="bold")
        elif lang_code in ["jp-JP"]:
            self.font = ctk.CTkFont(family=font_jp, size=14)
            self.font_bold = ctk.CTkFont(family=font_jp, size=15, weight="bold")
            self.font_title = ctk.CTkFont(family=font_jp, size=20, weight="bold")
        elif lang_code in ["zh-CN"]:
            self.font = ctk.CTkFont(family=font_cn, size=15)
            self.font_bold = ctk.CTkFont(family=font_cn, size=16, weight="bold")
            self.font_title = ctk.CTkFont(family=font_cn, size=20, weight="bold")
        elif lang_code in ["zh-TW"]:
            self.font = ctk.CTkFont(family=font_tw, size=15)
            self.font_bold = ctk.CTkFont(family=font_tw, size=16, weight="bold")
            self.font_title = ctk.CTkFont(family=font_tw, size=20, weight="bold")
        else:
            self.font = ctk.CTkFont(family=font_en, size=14)
            self.font_bold = ctk.CTkFont(family=font_en, size=15, weight="bold")
            self.font_title = ctk.CTkFont(family=font_en, size=20, weight="bold")

    def _build_header(self):
        header = ctk.CTkFrame(self, corner_radius=10)
        header.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 6))
        header.grid_columnconfigure(1, weight=1)

        title_lbl = ctk.CTkLabel(
            header,
            text=f"DELTA SYNTH — Quick Inference Studio v{APP_VERSION}",
            font=self.font_title,
            text_color="#18CFEF",
        )
        title_lbl.grid(row=0, column=0, padx=16, pady=(10, 2), sticky="w")

        sub_lbl = ctk.CTkLabel(
            header,
            text=hw_mgr.format_hardware_summary_th(self.hw_mode_var.get()),
            font=self.font,
            text_color="#94A3B8",
        )
        sub_lbl.grid(row=1, column=0, columnspan=2, padx=16, pady=(0, 10), sticky="w")
        self.hw_summary_lbl = sub_lbl

        ctrl_frame = ctk.CTkFrame(header, fg_color="transparent")
        ctrl_frame.grid(row=0, column=2, rowspan=2, padx=12, pady=8, sticky="e")

        ctk.CTkLabel(ctrl_frame, text="โหมดฮาร์ดแวร์:", font=self.font_bold).grid(row=0, column=0, padx=6)
        hw_values = [m[0] for m in HardwareAccelerator.MODES]
        self.hw_combo = ctk.CTkComboBox(
            ctrl_frame,
            values=hw_values,
            variable=self.hw_mode_var,
            command=self._on_hw_change,
            width=160,
            font=self.font,
        )
        self.hw_combo.grid(row=0, column=1, padx=6)

        self.fill_example_btn = ctk.CTkButton(
            ctrl_frame,
            text="เติมค่าตัวอย่าง (Auto-Fill Example)",
            command=self.fill_example_inputs,
            font=self.font,
            width=210,
        )
        self.fill_example_btn.grid(row=0, column=2, padx=6)

    def _on_hw_change(self, choice):
        self.hw_summary_lbl.configure(text=hw_mgr.format_hardware_summary_th(choice))
        self.log_message(f"[แจ้งเตือนระบบ] เปลี่ยนโหมดประมวลผลเป็น '{choice}' (CPU และการ์ดจอพร้อมทำงานร่วมกัน)")

    def _build_main_workspace(self):
        main_frame = ctk.CTkFrame(self)
        main_frame.grid(row=1, column=0, sticky="nsew", padx=14, pady=6)
        main_frame.grid_columnconfigure(0, weight=3)
        main_frame.grid_columnconfigure(1, weight=2)
        main_frame.grid_rowconfigure(0, weight=1)

        # Left Panel: Controls
        left = ctk.CTkFrame(main_frame)
        left.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        left.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkLabel(
            left,
            text="ขั้นตอนการทดสอบเรนเดอร์เสียงร้องจากไฟล์ .ds (Quick Inference Workflow)",
            font=self.font_bold,
            text_color="#18CFEF",
        ).grid(row=0, column=0, columnspan=2, padx=12, pady=(10, 8), sticky="w")

        self.btn_var = ctk.CTkButton(left, text="1. " + self.L("varckpt"), command=self.select_var_ckpt, font=self.font_bold, height=38)
        self.btn_var.grid(row=1, column=0, padx=10, pady=6, sticky="ew")

        self.btn_aco = ctk.CTkButton(left, text="2. " + self.L("acockpt"), command=self.select_aco_ckpt, font=self.font_bold, height=38)
        self.btn_aco.grid(row=1, column=1, padx=10, pady=6, sticky="ew")

        self.lbl_paths = ctk.CTkLabel(
            left,
            text="พาธที่เลือก: [Variance: ยังไม่ได้เลือก] | [Acoustic: ยังไม่ได้เลือก]",
            font=self.font,
            text_color="#CBD5E1",
        )
        self.lbl_paths.grid(row=2, column=0, columnspan=2, padx=12, pady=4, sticky="w")

        # Overwrite Parameters Frame
        over_frame = ctk.CTkFrame(left)
        over_frame.grid(row=3, column=0, columnspan=2, padx=10, pady=8, sticky="ew")
        over_frame.grid_columnconfigure((0, 1, 2), weight=1)

        ctk.CTkLabel(
            over_frame,
            text=self.L("overwrite") + " (เลือกพารามิเตอร์ที่ต้องการให้โมเดล Variance คำนวณทับลงในไฟล์ .ds)",
            font=self.font_bold,
        ).grid(row=0, column=0, columnspan=3, padx=10, pady=(8, 6), sticky="w")

        self.overdur = tk.BooleanVar(value=False)
        self.overpit = tk.BooleanVar(value=True)
        self.overbre = tk.BooleanVar(value=False)
        self.overene = tk.BooleanVar(value=False)
        self.overten = tk.BooleanVar(value=False)
        self.overvoc = tk.BooleanVar(value=False)

        ctk.CTkCheckBox(over_frame, text="dur (ความยาวโน้ต/คำอ่าน)", variable=self.overdur, font=self.font).grid(row=1, column=0, padx=10, pady=6, sticky="w")
        ctk.CTkCheckBox(over_frame, text="pit (ระดับเสียง/เอื้อน F0)", variable=self.overpit, font=self.font).grid(row=1, column=1, padx=10, pady=6, sticky="w")
        ctk.CTkCheckBox(over_frame, text="bre (เสียงลมหายใจ)", variable=self.overbre, font=self.font).grid(row=1, column=2, padx=10, pady=6, sticky="w")
        ctk.CTkCheckBox(over_frame, text="ene (พลังงานความดัง)", variable=self.overene, font=self.font).grid(row=2, column=0, padx=10, pady=6, sticky="w")
        ctk.CTkCheckBox(over_frame, text="ten (ความตึงเนื้อเสียง)", variable=self.overten, font=self.font).grid(row=2, column=1, padx=10, pady=6, sticky="w")
        ctk.CTkCheckBox(over_frame, text="voc (ความก้องของเสียง)", variable=self.overvoc, font=self.font).grid(row=2, column=2, padx=10, pady=6, sticky="w")

        # Speaker & Language Inputs with clear labels and examples
        inp_frame = ctk.CTkFrame(left)
        inp_frame.grid(row=4, column=0, columnspan=2, padx=10, pady=8, sticky="ew")
        inp_frame.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkLabel(inp_frame, text="ชื่อผู้พูด (Speaker Name) — ตัวอย่าง: speaker_01", font=self.font_bold).grid(row=0, column=0, padx=10, pady=(8, 2), sticky="w")
        ctk.CTkLabel(inp_frame, text="รหัสภาษาหลัก (Language Code) — ตัวอย่าง: th หรือ other", font=self.font_bold).grid(row=0, column=1, padx=10, pady=(8, 2), sticky="w")

        self.spk_var = tk.StringVar(value="speaker_01")
        self.spk_entry = ctk.CTkEntry(inp_frame, textvariable=self.spk_var, font=self.font, height=34)
        self.spk_entry.grid(row=1, column=0, padx=10, pady=(0, 10), sticky="ew")

        self.lcode_var = tk.StringVar(value="other")
        self.lcode_entry = ctk.CTkEntry(inp_frame, textvariable=self.lcode_var, font=self.font, height=34)
        self.lcode_entry.grid(row=1, column=1, padx=10, pady=(0, 10), sticky="ew")

        # Action Buttons
        btn_ds = ctk.CTkButton(left, text="3. " + self.L("getds"), command=self.select_ds_file, font=self.font_bold, height=40)
        btn_ds.grid(row=5, column=0, padx=10, pady=8, sticky="ew")

        btn_render = ctk.CTkButton(
            left,
            text="4. " + self.L("render"),
            command=self.start_render_async,
            font=self.font_bold,
            fg_color="#059669",
            hover_color="#10B981",
            height=40,
        )
        btn_render.grid(row=5, column=1, padx=10, pady=8, sticky="ew")

        btn_replay = ctk.CTkButton(left, text="5. " + self.L("replay"), command=self.replay_audio, font=self.font, height=36)
        btn_replay.grid(row=6, column=0, columnspan=2, padx=10, pady=(4, 10), sticky="ew")

        # Right Panel: Thai Guide & Examples for Quick Inference
        right = ctk.CTkFrame(main_frame)
        right.grid(row=0, column=1, sticky="nsew", padx=(0, 10), pady=10)
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            right,
            text="คู่มือสอนใช้งาน & ตัวอย่างการกรอกข้อมูล (Quick Inference Guide)",
            font=self.font_bold,
            text_color="#18CFEF",
        ).grid(row=0, column=0, padx=12, pady=(10, 6), sticky="w")

        guide_box = ctk.CTkTextbox(right, font=self.font, wrap="word")
        guide_box.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))
        guide_text = (
            "【วิธีใช้งานหน้าต่างทดสอบเสียงร้อง (Quick Inference)】\n"
            "1. กดปุ่ม [1. เลือกโฟลเดอร์ Checkpoint ของ Variance] (ไม่บังคับหากไฟล์ .ds มีค่าครบแล้ว):\n"
            "   • ตัวอย่างโฟลเดอร์: DiffSinger/checkpoints/my_singer_var\n\n"
            "2. กดปุ่ม [2. เลือกโฟลเดอร์ Checkpoint ของ Acoustic] (จำเป็นต้องเลือกเสมอ):\n"
            "   • ตัวอย่างโฟลเดอร์: DiffSinger/checkpoints/my_singer_aco\n"
            "   • ระบบจะอ่านไฟล์ config.yaml ในโฟลเดอร์เพื่อตรวจเช็คคุณลักษณะเสียงอัตโนมัติ\n\n"
            "3. การกรอกชื่อผู้พูด (Speaker) และรหัสภาษา (Language Code):\n"
            "   • ชื่อผู้พูด: ต้องตรงกับชื่อโฟลเดอร์ย่อยตอนเทรน เช่น speaker_01 หรือ th_female\n"
            "   • รหัสภาษา: หากไม่ได้แยกพจนานุกรมหลายภาษา ให้กรอก other หากใช้พจนานุกรมภาษาไทยให้กรอก th\n\n"
            "4. กดปุ่ม [3. เลือกไฟล์โปรเจกต์ทดสอบ (.ds)]:\n"
            "   • ระบบจะสแกนไฟล์ .ds ทันทีว่ามีข้อมูล dur, pitch, breathiness, energy, tension, voicing อยู่แล้วหรือไม่\n\n"
            "5. กดปุ่ม [4. สังเคราะห์และเรนเดอร์ไฟล์เสียง]:\n"
            "   • CPU และการ์ดจอ (CUDA / DirectML / ROCm / MPS) จะช่วยกันสังเคราะห์ไฟล์ .wav ออกมาในโฟลเดอร์เดียวกับไฟล์ .ds พร้อมเล่นเสียงให้ฟังอัตโนมัติ!"
        )
        guide_box.insert("1.0", guide_text)
        guide_box.configure(state="disabled")

    def _build_live_console(self):
        console_frame = ctk.CTkFrame(self)
        console_frame.grid(row=2, column=0, sticky="nsew", padx=14, pady=(4, 12))
        console_frame.grid_columnconfigure(0, weight=1)
        console_frame.grid_rowconfigure(1, weight=1)

        self.status_lbl = ctk.CTkLabel(
            console_frame,
            text="สถานะปัจจุบัน: พร้อมทำงาน — กรุณาเลือกโฟลเดอร์ Checkpoint และไฟล์ .ds เพื่อเริ่มสังเคราะห์เสียง",
            font=self.font_bold,
            text_color="#38BDF8",
        )
        self.status_lbl.grid(row=0, column=0, padx=12, pady=(8, 4), sticky="w")

        self.log_box = ctk.CTkTextbox(console_frame, height=180, font=self.font, wrap="word")
        self.log_box.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))
        self.log_message(f"[DELTA SYNTH Quick Inference v{APP_VERSION}] เริ่มต้นระบบสำเร็จ! รองรับทุกฮาร์ดแวร์ (CUDA / DirectML / ROCm / MPS / CPU+GPU Hybrid)")

    def log_message(self, msg: str):
        print(msg)
        try:
            self.log_box.insert("end", msg + "\n")
            self.log_box.see("end")
        except Exception:
            pass

    def fill_example_inputs(self):
        self.spk_var.set("speaker_01")
        self.lcode_var.set("other")
        self.overpit.set(True)
        self.overdur.set(False)
        self.status_lbl.configure(text="สถานะ: เติมค่าตัวอย่าง (speaker_01 / รหัสภาษา other / คำนวณ Pitch ใหม่) เรียบร้อยแล้ว!", text_color="#10B981")
        self.log_message("[ตัวอย่างการกรอก] ตั้งค่า Speaker = 'speaker_01', Language = 'other', Overwrite Pitch = True")

    def select_var_ckpt(self):
        global varckptQ
        varget = filedialog.askdirectory(title=self.L("getvar"), initialdir=ckpts)
        if not varget:
            return
        os.chdir(MAIN_PATH)
        varckpt = os.path.relpath(varget, ckpts)
        varckptQ = f'"{varckpt}"'
        self._update_path_banner()
        self.log_message(f"[เลือก Variance Checkpoint] {varckpt}")

    def select_aco_ckpt(self):
        global acockptQ, bre_status, ene_status, ten_status, voc_status
        acoget = filedialog.askdirectory(title=self.L("getaco"), initialdir=ckpts)
        if not acoget:
            return
        os.chdir(MAIN_PATH)
        acockpt = os.path.relpath(acoget, ckpts)
        acockptQ = f'"{acockpt}"'
        aco_config = os.path.join(acoget, "config.yaml")
        if os.path.exists(aco_config):
            try:
                with open(aco_config, "r", encoding="utf-8") as config:
                    conf = yaml.safe_load(config) or {}
                bre_status = bool(conf.get("use_breathiness_embed", False))
                ene_status = bool(conf.get("use_energy_embed", False))
                ten_status = bool(conf.get("use_tension_embed", False))
                voc_status = bool(conf.get("use_voicing_embed", False))
                self.log_message(
                    f"[อ่านค่า Acoustic Config สำเร็จ] {acockpt} | "
                    f"bre={bre_status}, ene={ene_status}, ten={ten_status}, voc={voc_status}"
                )
            except Exception as e:
                self.log_message(f"[คำเตือน] ไม่สามารถอ่าน config.yaml ใน {acockpt}: {e}")
        else:
            self.log_message(f"[คำเตือน] ไม่พบไฟล์ config.yaml ในโฟลเดอร์ {acoget} (กรุณาตรวจสอบว่าเลือกโฟลเดอร์หลักของ Checkpoint)")
        self._update_path_banner()

    def _update_path_banner(self):
        v_txt = varckptQ if varckptQ else "ยังไม่ได้เลือก"
        a_txt = acockptQ if acockptQ else "ยังไม่ได้เลือก"
        self.lbl_paths.configure(text=f"พาธที่เลือก: [Variance: {v_txt}] | [Acoustic: {a_txt}]")

    def select_ds_file(self):
        global dsinputQ, dslocQ, dsname2Q, postvarQ, postvardsQ, renderedQ, rendered_raw_path
        global hasdur, haspitch, hastension, hasvoicing, hasenergy, hasbreathiness

        dsinput = filedialog.askopenfilename(title=self.L("getds"), filetypes=[("DS files", "*.ds"), ("All files", "*.*")])
        if not dsinput:
            return
        self.log_message(f"[เลือกไฟล์ .ds] {dsinput}")
        self.log_message(self.L("eval"))

        try:
            with open(dsinput, "r", encoding="utf-8") as file:
                data = json.load(file)
        except Exception as e:
            diag = ThaiErrorDiagnostics.analyze_error(str(e), "การอ่านไฟล์โปรเจกต์ .ds")
            self.log_message(f"[ข้อผิดพลาด] {diag['title']}\nสาเหตุ: {diag['cause']}\nวิธีแก้ไข: {diag['solution']}")
            messagebox.showerror(diag["title"], f"สาเหตุ: {diag['cause']}\n\nวิธีแก้ไข:\n{diag['solution']}")
            return

        def _has_key(obj, target_key):
            if isinstance(obj, dict):
                if target_key in obj:
                    return True
                return any(_has_key(v, target_key) for v in obj.values())
            if isinstance(obj, list):
                return any(_has_key(item, target_key) for item in obj)
            return False

        hasdur = _has_key(data, "ph_dur")
        haspitch = _has_key(data, "f0_seq")
        hastension = _has_key(data, "tension")
        hasvoicing = _has_key(data, "voicing")
        hasenergy = _has_key(data, "energy")
        hasbreathiness = _has_key(data, "breathiness")

        for flag, key_msg in [
            (hasdur, "hasdur"),
            (haspitch, "haspitch"),
            (hastension, "hasten"),
            (hasvoicing, "hasvoc"),
            (hasenergy, "hasene"),
            (hasbreathiness, "hasbre"),
        ]:
            if flag:
                self.log_message("  ✓ " + self.L(key_msg))

        self.log_message(self.L("eval2"))
        dsinputQ = f'"{dsinput}"'
        dsloc = os.path.dirname(dsinput)
        dslocQ = f'"{dsloc}"'
        dsname = os.path.basename(dsinput)
        dsname2 = os.path.splitext(dsname)[0]
        dsname2Q = f'"{dsname2}"'
        postvar = dsname2 + "_var"
        postvarQ = f'"{postvar}"'
        postvards = os.path.join(dsloc, postvar + ".ds")
        postvardsQ = f'"{postvards}"'
        rendered_raw_path = os.path.join(dsloc, dsname2 + ".wav")
        renderedQ = f'"{rendered_raw_path}"'
        self.status_lbl.configure(text=f"สถานะ: โหลดไฟล์ {dsname} สำเร็จ พร้อมสังเคราะห์เสียง!", text_color="#10B981")

    def _run_cli_streaming(self, cmd: str, stage_label: str) -> bool:
        env = hw_mgr.build_execution_env(self.hw_mode_var.get())
        if is_windows():
            full_cmd = f'"{conda_path}" activate difftrainerA >nul && {cmd}'
        else:
            full_cmd = f'eval "$(conda shell.bash hook)" && "{conda_path}" activate difftrainerA && {cmd}'

        self.log_message(f"[{stage_label}] คำสั่งประมวลผล: {cmd}")
        try:
            with safe_chdir(diffolder):
                proc = subprocess.Popen(
                    full_cmd,
                    shell=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                )
                output_lines = []
                for line in proc.stdout:
                    clean_line = line.rstrip()
                    if clean_line:
                        output_lines.append(clean_line)
                        self.after(0, self.log_message, clean_line)
                proc.wait()
                if proc.returncode != 0:
                    err_blob = "\n".join(output_lines[-20:])
                    diag = ThaiErrorDiagnostics.analyze_error(err_blob, stage_label)
                    self.after(0, self._report_error_ui, diag)
                    return False
                return True
        except Exception as e:
            diag = ThaiErrorDiagnostics.analyze_error(str(e), stage_label)
            self.after(0, self._report_error_ui, diag)
            return False

    def _report_error_ui(self, diag: dict):
        self.status_lbl.configure(text=f"พบข้อผิดพลาด: {diag['title']}", text_color="#EF4444")
        msg = (
            f"❌ ข้อผิดพลาด: {diag['title']}\n"
            f"🔍 สาเหตุ: {diag['cause']}\n"
            f"🛠️ วิธีแก้ไข:\n{diag['solution']}"
        )
        self.log_message("\n" + "=" * 70 + "\n" + msg + "\n" + "=" * 70)
        messagebox.showerror(diag["title"], msg)

    def start_render_async(self):
        if not acockptQ:
            messagebox.showwarning("แจ้งเตือนข้อมูลไม่ครบ", "กรุณาเลือกโฟลเดอร์ Checkpoint ของ Acoustic (ปุ่มที่ 2) ก่อนทำการเรนเดอร์เสียง")
            return
        if not dsinputQ:
            messagebox.showwarning("แจ้งเตือนข้อมูลไม่ครบ", "กรุณาเลือกไฟล์โปรเจกต์ทดสอบ (.ds) (ปุ่มที่ 3) ก่อนทำการเรนเดอร์เสียง")
            return

        self.status_lbl.configure(text="กำลังสังเคราะห์เสียงด้วย CPU + การ์ดจอ... กรุณารอสักครู่", text_color="#F59E0B")
        threading.Thread(target=self._render_worker, daemon=True).start()

    def _render_worker(self):
        if os.path.exists(diffolder):
            hw_mgr.patch_diffsinger_for_universal_hardware(diffolder)

        spkname = self.spk_var.get().strip()
        langname = self.lcode_var.get().strip()
        pdur = self.overdur.get()
        ppit = self.overpit.get()
        pbre = self.overbre.get()
        prene = self.overene.get()
        pten = self.overten.get()
        pvoc = self.overvoc.get()

        if varckptQ != "":
            cmd1 = ["python", "scripts/infer.py", "variance", dsinputQ, "--exp", varckptQ]
            if spkname:
                cmd1.extend(["--spk", spkname])
            if langname:
                cmd1.extend(["--lang", langname])
            cmd1.extend(["--out", dslocQ, "--title", postvarQ])

            if pdur:
                cmd1.extend(["--predict", "dur"])
            if ppit:
                cmd1.extend(["--predict", "pitch"])
            if pbre:
                cmd1.extend(["--predict", "breathiness"])
            if prene:
                cmd1.extend(["--predict", "energy"])
            if pten:
                cmd1.extend(["--predict", "tension"])
            if pvoc:
                cmd1.extend(["--predict", "voicing"])

            any_selected = any([pdur, ppit, pbre, prene, pten, pvoc])
            if any_selected and not pbre and bre_status and not hasbreathiness:
                cmd1.extend(["--predict", "breathiness"])
            if any_selected and not prene and ene_status and not hasenergy:
                cmd1.extend(["--predict", "energy"])
            if any_selected and not pten and ten_status and not hastension:
                cmd1.extend(["--predict", "tension"])
            if any_selected and not pvoc and voc_status and not hasvoicing:
                cmd1.extend(["--predict", "voicing"])

            self.after(0, self.log_message, self.L("inf1"))
            ok1 = self._run_cli_streaming(" ".join(cmd1), "การอนุมานความแปรปรวน (Variance Inference)")
            if not ok1:
                return

            cmd2 = ["python", "scripts/infer.py", "acoustic", postvardsQ, "--exp", acockptQ]
            if spkname:
                cmd2.extend(["--spk", spkname])
            if langname:
                cmd2.extend(["--lang", langname])
            cmd2.extend(["--out", dslocQ, "--title", dsname2Q])

            self.after(0, self.log_message, self.L("inf2"))
            ok2 = self._run_cli_streaming(" ".join(cmd2), "การสังเคราะห์เนื้อเสียง (Acoustic Inference)")
            if not ok2:
                return
        else:
            cmd3 = ["python", "scripts/infer.py", "acoustic", dsinputQ, "--exp", acockptQ]
            if spkname:
                cmd3.extend(["--spk", spkname])
            if langname:
                cmd3.extend(["--lang", langname])
            cmd3.extend(["--out", dslocQ, "--title", dsname2Q])

            self.after(0, self.log_message, self.L("inf2"))
            ok3 = self._run_cli_streaming(" ".join(cmd3), "การสังเคราะห์เนื้อเสียง (Acoustic Inference)")
            if not ok3:
                return

        self.after(0, lambda: self.status_lbl.configure(text=f"สังเคราะห์เสียงเสร็จสมบูรณ์! บันทึกที่: {rendered_raw_path}", text_color="#10B981"))
        self.after(0, self.replay_audio)

    def replay_audio(self):
        if not rendered_raw_path or not os.path.exists(rendered_raw_path):
            self.log_message(f"[แจ้งเตือน] ยังไม่พบไฟล์เสียงที่เรนเดอร์: {rendered_raw_path}")
            return
        try:
            if is_windows():
                import winsound
                winsound.PlaySound(rendered_raw_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
            elif is_macos():
                subprocess.Popen(["afplay", rendered_raw_path])
            else:
                subprocess.Popen(["aplay", rendered_raw_path])
            self.log_message(f"[กำลังเล่นเสียง] {rendered_raw_path}")
        except Exception as e:
            self.log_message(f"{self.L('replayerror')}: {e}")


if __name__ == "__main__":
    app = QuickInferenceApp()
    app.mainloop()
