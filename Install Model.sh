python -m pip install --upgrade huggingface_hub

# โมเดลจำเป็นสำหรับการแปลงเสียงและสกัดฟีเจอร์
hf download lj1995/VoiceConversionWebUI --revision main \
  --include "hubert_base/*" --local-dir assets
hf download lj1995/VoiceConversionWebUI rmvpe.pt --revision main \
  --local-dir assets/rmvpe

# โมเดลจำเป็นสำหรับการฝึกสอน RVC v1 / v2
hf download lj1995/VoiceConversionWebUI --revision main \
  --include "pretrained/*" "pretrained_v2/*" --local-dir assets
hf download lj1995/VoiceConversionWebUI mute.zip --revision main \
  --local-dir .model-downloads
python -m zipfile -e .model-downloads/mute.zip logs

# โมเดลสำหรับการแยกเสียงร้อง PyMSS/MSST
hf download lj1995/VoiceConversionWebUI --revision main \
  --include "pymss_weights/*" --local-dir assets