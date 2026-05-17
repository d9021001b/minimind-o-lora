# MiniMind-O Heuristic Skill Layer

這個模組是受 `Learning Beyond Gradients` 啟發的 frozen-weight skill layer。它不做 LoRA、不反向傳播、不更新 MiniMind-O 權重，而是在推論前依照輸入型態與關鍵字套用可版本控管的 skill card、few-shot 範例與輸出限制。

## 能解決什麼

- 避免 LoRA 微調造成的參數干擾與災難性遺忘。
- 把新 skill 放在 JSON、程式規則、測試與記錄裡，方便增修、回滾與比較。
- 對格式控制、輸出規則、領域專名保護、任務路由很有效。
- 可搭配 WebUI，在不載入任何 LoRA adapter 的情況下套用台語 ASR 或 OCR 的推論規則。

## 不能解決什麼

- 它不會讓 frozen MiniMind-O 真正學到新的聲學特徵或視覺特徵。
- 如果 base model 完全辨識不了某種台語音素、口音或低品質圖片，heuristic prompt 只能改善輸出格式與部分偏誤，不能取代資料訓練。
- 對低階感知能力，長期仍建議把 heuristic 收集到的失敗案例整理成可訓練資料，再週期性做 LoRA 或全量後訓練。

## 使用方式

預覽某個輸入會套用哪些 skill：

```powershell
.\.venv\Scripts\python.exe .\scripts\heuristic_skill_layer.py `
  --config .\heuristic_skills\skills.json `
  --prompt "請把這段台語語音逐字轉寫" `
  --audio
```

啟動不載入 LoRA、只套用 heuristic skills 的 WebUI：

```powershell
.\run_omni_webui_heuristic_skills.ps1
```

也可以在原本 WebUI 指令加入：

```powershell
--lora_path none --heuristic_skills ..\heuristic_skills\skills.json
```

## 建議工作流

1. 先用 heuristic skills 跑 frozen model。
2. 把失敗案例記錄成「輸入、模型輸出、人工修正、失敗原因」。
3. 先修改 skill card、prompt、專名表或外部規則，跑回歸測試。
4. 如果同類失敗持續出現，再把案例整理進 LoRA dataset。

這樣可以把「快速學習」先放在可維護的程式層，只有當低階感知能力真的需要更新時，才進入 LoRA 微調。
