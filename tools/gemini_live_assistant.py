# -*- coding: utf-8 -*-
# ==============================================================================
# 1. Date     : 03/12/2569 BE (03 December 2026 CE)
# 2. File     : gemini_live_assistant.py
# 3. Version  : 1.0.0 (DELTA SYNTH Gemini 3.8 Live API Real-Time Vocal Studio Bridge)
# 4. Credits  : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
#               Original by Patiphat Wongyai (Delta)
# 5. Location : E:\Thai_RVC_WebUI_v.1.1\tools\gemini_live_assistant.py
# 6. Changes  :
#    - [v1.0.0] สร้างโมดูลเชื่อมต่อ Gemini Live API รุ่นล่าสุดผ่าน google-genai >= 2.3.0
#               รองรับ gemini-3.8-live (โต้ตอบเสียงสด), gemini-3.8-live-extended-thinking
#               (คิดเชิงลึกเบื้องหลัง + NON_BLOCKING Tools + interaction_status),
#               gemini-3.5-transcribe-live (ถอดเสียงคำร้องสด + Hybrid VAD),
#               และ gemini-3.5-live-translate-preview (แปลเสียงร้อง/พูดสด 70+ ภาษา)
#    - [v1.0.0] มาตรฐาน Zero Data Exposure: อ่าน GEMINI_API_KEY จาก Environment Variable เท่านั้น
# ==============================================================================

from __future__ import annotations

import asyncio
import os
import sys
import wave
from pathlib import Path
from typing import Awaitable, Callable, Dict, List, Optional

INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
INPUT_AUDIO_MIME = "audio/pcm;rate=16000"

MODEL_LIVE_VOICE = "gemini-3.8-live"
MODEL_LIVE_THINKING = "gemini-3.8-live-extended-thinking"
MODEL_LIVE_TRANSCRIBE = "gemini-3.5-transcribe-live"
MODEL_LIVE_TRANSLATE = "gemini-3.5-live-translate-preview"

DEFAULT_STUDIO_INSTRUCTION = (
    "คุณคือผู้ช่วยวิศวกรเสียง AI ประจำสตูดิโอ DELTA SYNTH (Thai RVC & DiffSinger AI) "
    "ให้คำแนะนำการตั้งค่า Pitch, Index Rate, Protect, การเตรียม Dataset ภาษาไทย Rule 10 "
    "และการปรับอารมณ์เสียงร้องอย่างกระชับ ชัดเจน และเป็นมิตร"
)


def _load_genai():
    try:
        from google import genai
        from google.genai import types
        return genai, types
    except ImportError as exc:
        raise RuntimeError(
            "ไม่พบไลบรารี 'google-genai' (>=2.3.0) กรุณาติดตั้งด้วยคำสั่ง: "
            "runtime\\python.exe -m pip install -U google-genai"
        ) from exc


def resolve_api_key(explicit_key: Optional[str] = None) -> str:
    """อ่าน API Key อย่างปลอดภัยจาก Environment Variable (ไม่ฮาร์ดโค้ดในซอร์สโค้ด)"""
    key = (explicit_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not key:
        raise ValueError(
            "ไม่พบ GEMINI_API_KEY ในตัวแปรสภาพแวดล้อม กรุณาตั้งค่าเช่น set GEMINI_API_KEY=... ก่อนเชื่อมต่อ"
        )
    return key


def read_wav_pcm16_chunks(wav_path: str, chunk_bytes: int = 6400) -> List[bytes]:
    """อ่านไฟล์ WAV (16-bit mono 16kHz) เป็นก้อน Raw PCM สำหรับส่งเข้า send_realtime_input"""
    p = Path(wav_path)
    if not p.is_file():
        raise FileNotFoundError(f"ไม่พบไฟล์เสียง: {wav_path}")
    chunks: List[bytes] = []
    with wave.open(str(p), "rb") as wf:
        if wf.getsampwidth() != 2 or wf.getnchannels() != 1:
            raise ValueError("ไฟล์อินพุตต้องเป็น WAV 16-bit Mono (แนะนำ 16kHz)")
        while True:
            data = wf.readframes(chunk_bytes // 2)
            if not data:
                break
            chunks.append(data)
    return chunks


def save_pcm24k_wav(pcm_chunks: List[bytes], output_wav: str) -> Path:
    """บันทึก Raw PCM 24kHz 16-bit Mono ที่ได้รับจาก Gemini Live API เป็นไฟล์ WAV"""
    out_path = Path(output_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(OUTPUT_SAMPLE_RATE)
        for chunk in pcm_chunks:
            if chunk:
                wf.writeframes(chunk)
    return out_path


class GeminiLiveStudioBridge:
    """
    ตัวเชื่อมต่อ Gemini Live API (WebSocket) สำหรับ DELTA SYNTH RVC & DiffSinger Studio
    - ใช้ `send_realtime_input` สำหรับสตรีมเสียง/ข้อความ/วิดีโอแบบเรียลไทม์
    - ประมวลผลทุก `part` ใน `server_content.model_turn.parts`
    - เคลียร์คิวเสียงทันทีเมื่อได้รับสัญญาณ `interrupted=True`
    - ติดตาม `interaction_status` (`IN_PROGRESS` / `IDLE`) เมื่อใช้โหมด Extended Thinking
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        system_instruction: str = DEFAULT_STUDIO_INSTRUCTION,
    ) -> None:
        self._api_key = resolve_api_key(api_key)
        self.system_instruction = system_instruction

    def _create_client(self):
        genai, types = _load_genai()
        return genai.Client(api_key=self._api_key), types

    def build_voice_config(
        self,
        extended_thinking: bool = False,
        thinking_level: str = "low",
        non_blocking_tools: Optional[List[dict]] = None,
    ):
        _, types = _load_genai()
        kwargs: Dict[str, object] = {
            "response_modalities": [types.Modality.AUDIO],
            "system_instruction": types.Content(
                parts=[types.Part(text=self.system_instruction)]
            ),
            "input_audio_transcription": types.AudioTranscriptionConfig(),
            "output_audio_transcription": types.AudioTranscriptionConfig(),
        }
        if extended_thinking:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)
        if non_blocking_tools:
            # บังคับ behavior="NON_BLOCKING" สำหรับ Gemini 3.8 Live / Extended Thinking
            decls = []
            for tool in non_blocking_tools:
                t_copy = dict(tool)
                t_copy["behavior"] = "NON_BLOCKING"
                decls.append(t_copy)
            kwargs["tools"] = [{"function_declarations": decls}]
        return types.LiveConnectConfig(**kwargs)

    async def run_voice_turn(
        self,
        text_prompt: Optional[str] = None,
        pcm16k_chunks: Optional[List[bytes]] = None,
        extended_thinking: bool = False,
        thinking_level: str = "low",
        on_audio_chunk: Optional[Callable[[bytes], Awaitable[None]]] = None,
        on_interrupted: Optional[Callable[[], Awaitable[None]]] = None,
    ) -> Dict[str, object]:
        """ส่งข้อความหรือสตรีมเสียง PCM 16kHz เข้า Gemini 3.8 Live และรับเสียง PCM 24kHz + คำถอดเสียง"""
        client, types = self._create_client()
        model = MODEL_LIVE_THINKING if extended_thinking else MODEL_LIVE_VOICE
        config = self.build_voice_config(
            extended_thinking=extended_thinking,
            thinking_level=thinking_level,
        )

        audio_queue: List[bytes] = []
        input_transcripts: List[str] = []
        output_transcripts: List[str] = []

        async with client.aio.live.connect(model=model, config=config) as session:
            if text_prompt:
                await session.send_realtime_input(text=text_prompt)
            if pcm16k_chunks:
                for chunk in pcm16k_chunks:
                    await session.send_realtime_input(
                        audio=types.Blob(data=chunk, mime_type=INPUT_AUDIO_MIME)
                    )
                await session.send_realtime_input(audio_stream_end=True)

            async for response in session.receive():
                content = getattr(response, "server_content", None)
                if content:
                    if getattr(content, "interrupted", False) is True:
                        audio_queue.clear()
                        if on_interrupted is not None:
                            await on_interrupted()

                    model_turn = getattr(content, "model_turn", None)
                    if model_turn and getattr(model_turn, "parts", None):
                        for part in model_turn.parts:
                            inline = getattr(part, "inline_data", None)
                            if inline and getattr(inline, "data", None):
                                audio_queue.append(inline.data)
                                if on_audio_chunk is not None:
                                    await on_audio_chunk(inline.data)

                    in_tr = getattr(content, "input_transcription", None)
                    if in_tr and getattr(in_tr, "text", None):
                        input_transcripts.append(in_tr.text)

                    out_tr = getattr(content, "output_transcription", None)
                    if out_tr and getattr(out_tr, "text", None):
                        output_transcripts.append(out_tr.text)

                # ติดตามวงจรชีวิต: โหมด Extended Thinking ใช้ interaction_status == "IDLE"
                if extended_thinking:
                    if getattr(response, "interaction_status", None) == "IDLE":
                        break
                elif content and getattr(content, "turn_complete", False):
                    break

        return {
            "model": model,
            "audio_chunks": audio_queue,
            "input_transcript": "".join(input_transcripts).strip(),
            "output_transcript": "".join(output_transcripts).strip(),
        }

    async def transcribe_audio_stream(
        self,
        pcm16k_chunks: List[bytes],
    ) -> Dict[str, object]:
        """ถอดเสียงพูด/คำร้องแบบเรียลไทม์ด้วย gemini-3.5-transcribe-live พร้อม Hybrid VAD"""
        client, types = self._create_client()
        config = types.LiveConnectConfig(
            response_modalities=["TEXT"],
            input_audio_transcription=types.AudioTranscriptionConfig(),
        )
        interim_list: List[str] = []
        final_list: List[str] = []

        async with client.aio.live.connect(model=MODEL_LIVE_TRANSCRIBE, config=config) as session:
            for chunk in pcm16k_chunks:
                await session.send_realtime_input(
                    audio=types.Blob(data=chunk, mime_type=INPUT_AUDIO_MIME)
                )
            # Hybrid VAD: แจ้งจุดสิ้นสุดเสียงทันทีเพื่อลด Latency เป็นศูนย์
            await session.send_realtime_input(audio_stream_end=True)

            async for response in session.receive():
                content = getattr(response, "server_content", None)
                if not content:
                    continue
                interim = getattr(content, "interim_input_transcription", None)
                if interim and getattr(interim, "text", None):
                    interim_list.append(interim.text)
                final_tr = getattr(content, "input_transcription", None)
                if final_tr and getattr(final_tr, "text", None):
                    final_list.append(final_tr.text)
                if getattr(content, "turn_complete", False):
                    break

        return {
            "model": MODEL_LIVE_TRANSCRIBE,
            "interim": interim_list,
            "transcript": "".join(final_list).strip(),
        }

    async def translate_audio_stream(
        self,
        pcm16k_chunks: List[bytes],
        target_language_code: str = "th",
        echo_target_language: bool = True,
    ) -> Dict[str, object]:
        """แปลเสียงพูด/ร้องแบบเรียลไทม์ด้วย gemini-3.5-live-translate-preview"""
        client, types = self._create_client()
        config = types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            translation_config=types.TranslationConfig(
                target_language_code=target_language_code,
                echo_target_language=echo_target_language,
            ),
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
        )
        audio_chunks: List[bytes] = []
        out_texts: List[str] = []

        async with client.aio.live.connect(model=MODEL_LIVE_TRANSLATE, config=config) as session:
            for chunk in pcm16k_chunks:
                await session.send_realtime_input(
                    audio=types.Blob(data=chunk, mime_type=INPUT_AUDIO_MIME)
                )
            await session.send_realtime_input(audio_stream_end=True)

            async for response in session.receive():
                content = getattr(response, "server_content", None)
                if not content:
                    continue
                if getattr(content, "interrupted", False) is True:
                    audio_chunks.clear()
                model_turn = getattr(content, "model_turn", None)
                if model_turn and getattr(model_turn, "parts", None):
                    for part in model_turn.parts:
                        inline = getattr(part, "inline_data", None)
                        if inline and getattr(inline, "data", None):
                            audio_chunks.append(inline.data)
                out_tr = getattr(content, "output_transcription", None)
                if out_tr and getattr(out_tr, "text", None):
                    out_texts.append(out_tr.text)
                if getattr(content, "turn_complete", False):
                    break

        return {
            "model": MODEL_LIVE_TRANSLATE,
            "target_language": target_language_code,
            "audio_chunks": audio_chunks,
            "translated_text": "".join(out_texts).strip(),
        }


if __name__ == "__main__":
    print(
        f"[DELTA SYNTH] Gemini Live Studio Bridge v1.0.0 ready.\n"
        f"  Voice Model      : {MODEL_LIVE_VOICE}\n"
        f"  Thinking Model   : {MODEL_LIVE_THINKING}\n"
        f"  Transcribe Model : {MODEL_LIVE_TRANSCRIBE}\n"
        f"  Translate Model  : {MODEL_LIVE_TRANSLATE}\n"
        f"  API Key Status   : {'CONFIGURED' if (os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')) else 'NOT SET (set GEMINI_API_KEY)'}"
    )