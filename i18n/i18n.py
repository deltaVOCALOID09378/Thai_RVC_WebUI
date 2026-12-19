# -*- coding: utf-8 -*-
# ==============================================================================
# File: i18n.py
# Path: i18n\i18n.py
# Description: RVC WebUI Core Module / โมดูลหลัก RVC WebUI
# Version: 1.4 (Python 3.12+ Safe Locale Resolution)
# Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
# [ Original by "RVC-Project" ]
# ==============================================================================
import json
import locale
import os


def load_language_list(language):
    locale_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "locale", f"{language}.json")
    with open(locale_path, "r", encoding="utf-8") as f:
        return json.load(f)


class I18nAuto:
    def __init__(self, language=None):
        if language in ["Auto", None]:
            try:
                loc = locale.getlocale()[0]
            except Exception:
                loc = None
            language = loc or "en_US"
        locale_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "locale", f"{language}.json")
        if not os.path.exists(locale_path):
            language = "en_US"
        self.language = language
        self.language_map = load_language_list(language)

    def __call__(self, key):
        return self.language_map.get(key, key)

    def __repr__(self):
        return "Use Language: " + self.language
