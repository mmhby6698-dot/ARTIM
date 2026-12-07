# زیرلایهٔ هوش ۰.۱۵

بسترهای فیزیکی بیشتر برای تکامل آزاد — **بدون** هدف، پاداش یا سیاست از پیش نوشته. حافظهٔ کوتاه‌مدت (۰.۱۴) سر جایش است و دوباره پیاده نشده.

## ۲. پیش‌بینی
خروجی‌های `predict_energy` / `predict_food` در مغز open. تیک بعد، اختلاف با واقعیت به‌صورت حسگرهای `pred_err_*` دیده می‌شود (فیزیک mismatch، نه نمرهٔ انتخاب).

## ۳. بدن غنی‌تر
کانال‌های `push`، `mark`، `pickup`، `drop`، `share`، `teach` با هزینهٔ انرژی. علامت روی زمین (`TraceField`) حس می‌شود. جهش فقط سیم‌کشی را عوض می‌کند.

## ۴. جامعهٔ پایدارتر
- روی انقراض واقعی همان قانون longest-lived reseed می‌ماند.
- تولد: کپی ضعیف مقادیر STM والد (`open_natal_stm_frac`) + کمی نرم‌کردن انرژی والد.
- `share` / `teach` فیزیکی برای همسایهٔ مجاور.

## ۵. فشار طبیعی
پیش‌فرض‌های `config.json`: منابع کمیاب‌تر، `rich_brain_cost` بالاتر، شب/خطر/طوفان کمی سخت‌تر. `rich_world` همچنان قابل خاموش‌کردن است.

### دکمه‌های مهم config
`trace_duration`, `trace_decay`, `mark_cost`, `push_cost`, `share_energy_amount`, `teach_cost`, `open_natal_stm_frac`, `open_birth_energy_fraction`, `open_founder_connections`, `rich_brain_cost`, `hazard_drain`, `night_metabolism_bonus`

## ۶. مشاهده
`open_observation_stats()` و پنل «تکامل آزاد» — فقط نمایش. در reseed/تولیدمثل/fitness استفاده نمی‌شود.

## صداقت
این هنوز AGI نیست؛ فقط زیرلایه‌ای است که تکامل *ممکن است* از آن رفتار بسازد.
