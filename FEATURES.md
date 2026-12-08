> **alpha.5:** زبانه و حالت «یادگیرنده» (v0.17) حذف شد و فقط یک نقشه وجود دارد (بخش «نقشه» در README).

> **alpha.4:** ARTIM اکنون فقط تک‌موجودی است. بخش‌هایی از این سند که از جمعیت، تکامل آزاد، شکافت، چندگونه‌ای، چندجهانی یا معیارهای جمعیتی حرف می‌زنند **حذف شده‌اند** و فقط کد قدیمی در تاریخچهٔ git (پیش از این کامیت) هست. ویژگی‌های فعلی در `README.md` آمده‌اند: موجود نسخهٔ ۲، یادگیرندهٔ ۰٫۱۷، ذخیرهٔ نسخه‌دار مغز، مغز آموزش‌دیدهٔ همراه.

# دفتر قابلیت‌ها — باز شو (BazoSho)

این سند «دفتر قابلیت» پروژه است (قانون ۲). هر ردیف فقط زمانی وضعیت «پیاده‌شده» دارد که کد واقعی، آزمون اجراشدنی و نتیجه ثبت‌شده داشته باشد. وجود نام یک قابلیت در مستندات به معنای پیاده‌سازی آن نیست.

## راهنمای وضعیت

| نشان | معنا |
|---|---|
| ✅ | پیاده‌سازی‌شده و با آزمون خودکار پوشش داده شده |
| ◐ | جزئی / محدود؛ دامنه دقیق در ستون توضیح |
| ✗ | پیاده‌سازی نشده (حتی اگر در مستندات نسخه ۰.۱ ادعا شده باشد) |
| ⏳ | برنامه‌ریزی‌شده برای نسخه‌های بعدی |

آزمون‌ها: `py -3 -m unittest discover -s tests -t .` — نتیجه ثبت‌شده: ۳۴۰ آزمون، OK (`docs/TEST_LOG.md`).

---

## ۱. نسخه ۰.۱ — وضعیت واقعی پس از بازبینی کد

پیش از توسعه، همه فایل‌های نسخه ۰.۱ خوانده شد. نسخه پشتیبان دست‌نخورده: `backups/bazosho_0.1/`.

### ۱.۱ قابلیت‌های تأییدشده (همه در ۰.۳ حفظ شده‌اند)

| قابلیت | نسخه | وضعیت | محل کد | آزمون | وابستگی |
|---|---|---|---|---|---|
| موتور اجرای نوبتی (Tick) | ۰.۱ | ✅ | `core/engine.py::SimulationEngine.step` | `tests/test_v02_engine.py` | — |
| جهان شبکه‌ای با منابع | ۰.۱ | ✅ | `world/environment.py` | `tests/test_v02_compat.py` | — |
| فاصله/کران‌بندی موقعیت | ۰.۱ | ✅ | `world/physics.py` | غیرمستقیم | — |
| موجود دیجیتال با بدن و متابولیسم | ۰.۱ | ✅ | `entity/organism.py::apply_action` | `tests/test_v02_compat.py` | — |
| گراف شناختی پیش‌فرض (۶ گره) | ۰.۱ | ✅ | `cognition/graph.py::build_default_architecture` | `tests/test_v02_architectures.py` | — |
| جهش وزن/افزودن گره هنگام تولیدمثل | ۰.۱ | ✅ | `cognition/graph.py` | `tests/test_v02_architectures.py` | — |
| تولیدمثل یک‌والدی با آستانه انرژی | ۰.۱ | ✅ | `entity/evolution.py::reproduce` | `tests/test_v02_engine.py`, `tests/test_v03_engine.py` | — |
| ذخیره/بارگذاری JSON وضعیت جهان | ۰.۱ | ✅ | `storage/persistence.py`, `core/engine.py::to_dict/from_dict` | `tests/test_v02_engine.py`, `tests/test_v03_engine.py` | — |
| آرشیو موجودات حذف‌شده | ۰.۱ | ✅ از ۰.۳ روی دیسک | `storage/history.py`, `storage/archive.py` | `tests/test_v03_engine.py`, `tests/test_v03_archive.py` | سیستم فایل |
| جداسازی خطای موجود از جهان | ۰.۱ | ◐ | `core/sandbox.py` | `tests/test_v02_engine.py` | try/except + بودجه؛ worker ایزوله ۰.۷ برای تصمیم ناشناخته |
| رابط Tkinter خالق | ۰.۱ | ✅ (بدون بازبینی بصری) | `god_mode/interface.py` | `tests/test_v02_gui.py` | نمایشگر |
| قوانین جهان قابل تغییر | ۰.۱ | ✅ | `core/laws.py` | `tests/test_v02_engine.py` | — |

### ۱.۲ ادعاهای ۰.۱ که وجود نداشتند (حذف نشدند؛ صادقانه علامت‌گذاری شدند)

| ادعای ۰.۱ | واقعیت اولیه | وضعیت فعلی |
|---|---|---|
| تولیدمثل با ترکیب دو معماری (Crossover) | فقط یک والد کپی و جهش می‌شد | ✅ نسخه ۰.۳ |
| نسخه‌بندی DAG و بازیابی نسخه‌های قبلی | فقط فهرست درون‌حافظه‌ای ۵۰ اسنپ‌شات | ◐ تاریخچه معماری ۰.۲؛ DAG جهان ⏳ ۰.۸ |
| ذخیره خودکار / فشرده | وجود نداشت | ⏳ ۰.۸ |
| فراموشی انتخابی | وجود نداشت | ⏳ ۰.۴ |
| حافظه کوتاه/بلند/رویدادی/ساختاری | یک دیکشنری + یک گره EMA | ◐ ساختار حافظه ۰.۲؛ حافظه رویدادی ⏳ ۰.۴ |
| موانع، اشیا و چالش‌های محیطی | `environment.objects` بی‌استفاده | ⏳ ۰.۵ |
| شجره‌نامه و نمودار نسل‌ها | فقط `parent_id` | ✅ درخت شجره ۰.۳ |
| «مصرف زیر 200MB» | اندازه‌گیری نشده بود | در `docs/TEST_LOG.md` اندازه‌گیری شد |
| اجرای ایزوله بدون دسترسی به فایل | فقط try/except | ✅ در worker ۰.۷؛ معماری‌های داخلی درون‌پروسه |

### ۱.۳ اشکالات واقعی ۰.۱ و وضعیت آن‌ها

| # | اشکال | وضعیت |
|---|---|---|
| B1 | اکثر کلیدهای `config.json` نادیده گرفته می‌شد | رفع شد (۰.۲) |
| B2 | معماری پیش‌فرض یکسان و غیرقابل‌تغییر | رفع شد (۰.۲) |
| B3 | وابستگی موتور به نام کانال‌های حرکتی | رفع شد (۰.۲) |
| B4 | آستانه تولیدمثل ناسازگار (۱۰۰/۱۵۰) | رفع شد (۰.۲) |
| B5 | نمردن موجود گرسنه روی غذا | رفع شد (۰.۲) |
| B6 | گم‌شدن خطای شناختی | رفع شد (۰.۲) |
| B7 | نبود حذف گره | رفع شد (۰.۲) |
| B8 | ترتیب ارزیابی نادرست گراف | رفع شد (۰.۲) |
| B9 | `max_age` و `physics_friction` بی‌اثر | ⏳ ۰.۵ |
| B10 | اسنپ‌شات‌های سنگین RAM | ◐ ذخیره هر جهان روی دیسک (۰.۸)؛ تاریخچه RAM هنوز محدود |
| B11 | نبود آزمون | ۳۴۰ آزمون (۰.۱۵.۰) |
| B12 | استارترهای شناختی نزدیک غذا می‌ایستند | ثبت شد؛ تغییر نکرد (۰.۸) |

---

## ۲. نسخه ۰.۲ — آزادی واقعی معماری شناختی

| قابلیت | نسخه | وضعیت | محل کد | آزمون | وابستگی |
|---|---|---|---|---|---|
| قرارداد مشاهده/عمل/منابع | ۰.۲ | ✅ | `cognition/contract.py` | `tests/test_v02_contract.py` | — |
| استقلال موتور از نوع معماری | ۰.۲ | ✅ | `core/engine.py`, `entity/organism.py` | `tests/test_v02_engine.py` | registry |
| معماری خالی / ساخت از صفر | ۰.۲ | ✅ | `cognition/graph.py::create_blank` | `tests/test_v02_architectures.py` | — |
| ثبت/کشف انواع معماری | ۰.۲ | ✅ | `cognition/registry.py` | `tests/test_v02_contract.py` | — |
| افزودن/حذف جزء، اتصال/قطع | ۰.۲ | ✅ | `cognition/graph.py` | `tests/test_v02_architectures.py` | بودجه |
| پردازشگر عبارت امن | ۰.۲ | ✅ | `cognition/safe_expr.py` | همان | — |
| تغییر ساختار حافظه/تصمیم/یادگیری | ۰.۲ | ✅ | `cognition/graph.py` | همان | — |
| جدول قواعد / ماشین حالت / بازتاب | ۰.۲ | ✅ | `cognition/declarative.py` | همان | مفسر امن |
| کتابخانه مستقل معماری | ۰.۲ | ✅ | `storage/architecture_store.py` | `tests/test_v02_storage.py` | دیسک |
| تاریخچه و بازگردانی معماری | ۰.۲ | ✅ | `cognition/versioning.py` | همان | — |
| آزمایشگاه مقایسه معماری | ۰.۲ | ✅ | `cognition/lab.py` | `tests/test_v02_lab.py` | — |
| بودجه اجزا/اتصال/گام/جمعیت | ۰.۲ | ✅ | `cognition/contract.py`, `core/sandbox.py` | `tests/test_v02_contract.py` | config |
| سازگاری ذخیره ۰.۱ | ۰.۲ | ✅ | `cognition/registry.py` | `tests/test_v02_compat.py` | — |

---

## ۳. نسخه ۰.۳ — تکامل واقعی

### ۳.۱ ترکیب و سازگاری

| قابلیت | نسخه | وضعیت | محل کد | آزمون | وابستگی |
|---|---|---|---|---|---|
| تشخیص سازگاری پیش از ترکیب | ۰.۳ | ✅ | `cognition/compatibility.py` | `tests/test_v03_compatibility.py` | profile معماری |
| رد معماری بدون کانال عمل | ۰.۳ | ✅ | همان | `test_silent_architecture_is_incompatible` | — |
| رد حسگر ناموجود | ۰.۳ | ✅ | همان | `test_missing_sensor_is_incompatible` | — |
| رد سرریز بودجه ترکیب | ۰.۳ | ✅ | همان | `test_budget_overflow_is_incompatible` | Limits |
| Crossover ساختاری گراف | ۰.۳ | ✅ | `cognition/graph.py::crossover_with` | `tests/test_v03_hybrid.py` | — |
| Crossover جدول قواعد | ۰.۳ | ✅ | `cognition/declarative.py` | همان | مفسر امن |
| Crossover ماشین حالت | ۰.۳ | ✅ | همان | همان | — |
| Crossover بازتاب | ۰.۳ | ✅ | همان | همان | — |
| ترکیب ناهم‌نوع (Composite) | ۰.۳ | ✅ | `cognition/hybrid.py::CompositeArchitecture` | همان | — |
| داور وزنی/اکثریت/اولویت | ۰.۳ | ✅ | همان | همان | — |
| یادگیری وزن داور | ۰.۳ | ✅ | `CompositeArchitecture.learn` | `test_learning_rewards_the_aligned_sub` | — |
| ارزیابی کاندیدا قبل از پذیرش | ۰.۳ | ✅ | `cognition/hybrid.py::evaluate_recombination` | `test_acceptance_evaluation_structure`, `test_candidate_can_be_rejected` | آزمایشگاه |
| رد کاندیدا بدون هزینه/فرزند | ۰.۳ | ✅ | `entity/evolution.py::combine` | `tests/test_v03_engine.py` | — |

### ۳.۲ تکثیر و وراثت

| قابلیت | نسخه | وضعیت | محل کد | آزمون | وابستگی |
|---|---|---|---|---|---|
| تکثیر چندوالدی | ۰.۳ | ✅ | `EvolutionSystem.combine`, `core/engine.py::_multi_parent_reproduction` | `test_two_parents_produce_a_composite_child` | سازگاری |
| هزینه انرژی مشترک والدین | ۰.۳ | ✅ | `EvolutionSystem.combine` | `test_energy_cost_is_paid_only_on_acceptance` | — |
| شعاع و شانس جفت‌گیری | ۰.۳ | ✅ | `core/engine.py`, `core/laws.py` | همان | — |
| ترجیح تنوع گونه‌ای در انتخاب جفت | ۰.۳ | ✅ | `_multi_parent_reproduction` | غیرمستقیم | گونه |
| حفظ تکثیر یک‌والدی | ۰.۳ | ✅ | `EvolutionSystem.reproduce` | `tests/test_v02_engine.py` | — |
| ثبت والدین، نسل، روش تولد و منشأ | ۰.۳ | ✅ | `entity/organism.py::arch_origin`, `storage/genealogy.py` | `tests/test_v03_lineage.py` | — |

### ۳.۳ شجره، گونه، آرشیو

| قابلیت | نسخه | وضعیت | محل کد | آزمون | وابستگی |
|---|---|---|---|---|---|
| شجره‌نامه درختی | ۰.۳ | ✅ | `storage/genealogy.py` | `tests/test_v03_lineage.py` | — |
| ثبت اجداد/نوادگان/نسل | ۰.۳ | ✅ | همان | همان | — |
| ثبت تغییرات هر نسل | ۰.۳ | ✅ | `Genealogy.by_generation`, `changes_since` | همان | — |
| ثبت روش تولد/جهش/سازگاری/ارزیابی | ۰.۳ | ✅ | `core/engine.py::_register_birth` | `tests/test_v03_engine.py` | — |
| امضای ساختاری گونه | ۰.۳ | ✅ | `cognition/species.py` | `tests/test_v03_species.py` | — |
| شمارش جمعیت/انقراض گونه | ۰.۳ | ✅ | `SpeciesRegistry.refresh` | همان | — |
| شاخص تنوع شانون | ۰.۳ | ✅ | `SpeciesRegistry.diversity` | همان | — |
| نمونه گونه منقرض | ۰.۳ | ✅ | `SpeciesRegistry.sample` | همان | — |
| بازیابی گونه تاریخی | ۰.۳ | ✅ | `SimulationEngine.restore_species` | `tests/test_v03_engine.py` | — |
| حداقل گونه برای حفظ تنوع | ۰.۳ | ✅ | `_maintain_diversity` | همان | config |
| آرشیو JSONL موجودات/گونه/شجره | ۰.۳ | ✅ | `storage/archive.py` | `tests/test_v03_archive.py`, `tests/test_v03_engine.py` | دیسک |
| ذخیره شجره/گونه در وضعیت جهان | ۰.۳ | ✅ | `core/engine.py::to_dict/from_dict` | `tests/test_v03_engine.py` | — |
| پنل گونه‌ها و شجره | ۰.۳ | ✅ (بدون بازبینی بصری) | `god_mode/interface.py` | `tests/test_v02_gui.py` | Tkinter |

---

## ۴. نسخه ۰.۸ — جهان‌های مستقل، حافظه و سنجش

نسخه ۰.۸ به‌عنوان «نسخه آخر درخواستی» ساخته شد و سپس لایه ۰.۷ (فراشناخت و ایزوله) روی آن اضافه شد. سه لایه پیش‌نیاز (۰.۴ حافظه، ۰.۵ جهان پویا، ۰.۶ سنجش) به‌صورت **جزئی** در همین نسخه آمده‌اند. ستون وضعیت، دقیقاً همان چیزی است که کد و آزمون پشتیبانی می‌کنند.

### ۴.۱ Multiverse (هسته ۰.۸)

| قابلیت | وضعیت | محل کد | آزمون | وابستگی |
|---|---|---|---|---|
| جهان مستقل با موتور، قانون، شجره، گونه و آرشیو جدا | ✅ | `multiverse/manager.py::MultiverseManager.create_world` | `tests/test_v08_multiverse.py` | engine |
| فعال‌سازی/جابه‌جایی جهان فعال | ✅ | `activate` | همان | — |
| اجرای مستقل و توقف مستقل | ✅ | `step_world`, `pause_world`, `resume_world` | `test_default_world_and_independent_ticks`, `test_pause_blocks_progress` | — |
| سرعت زمانی مستقل (کسرها انباشته می‌شوند) | ✅ | `set_speed`, `advance_world` | `test_fractional_speed_accumulates` | — |
| شاخه‌سازی از وضعیت یک جهان | ✅ | `branch_world` | `test_branch_is_independent_after_fork` | engine.to_dict |
| ذخیره/بارگذاری هر جهان + فهرست | ✅ | `save_world`, `load_world_file`, `save_index` | `test_save_and_load_world` | دیسک |
| مقایسه جهان‌ها (جمعیت، گونه، تنوع، نسل، انرژی، خطا) | ✅ | `compare_worlds`, `world_metrics` | `test_compare_worlds` | — |
| انتقال کنترل‌شده موجود | ✅ | `check_transfer`, `transfer_organism` | `test_transfer_accepts_compatible_organism` | سازگاری |
| بررسی قوانین/منابع/حسگر/بودجه پیش از انتقال | ✅ | `check_transfer` | سه آزمون رد انتقال | — |
| ثبت تاریخچه انتقال | ✅ | `transfer_history` | `test_transfer_accepts_compatible_organism` | — |
| پنل جهان‌های موازی | ✅ (بدون بازبینی بصری) | `god_mode/interface.py` | `tests/test_v02_gui.py` + وجود متدها | Tkinter |
| زمان‌بندی پیش‌دستانه/موازی واقعی (Thread/Process) | ✗ | — | — | خارج از این نسخه؛ اجرا نوبتی است |

### ۴.۲ حافظه (بخشی از ۰.۴)

| قابلیت | وضعیت | محل کد | آزمون |
|---|---|---|---|
| حافظه کاری محدود | ✅ | `cognition/memory.py` | `tests/test_v08_memory.py` |
| حافظه رویدادی محدود با اهمیت | ✅ | همان | `test_forgetting_keeps_high_salience` |
| فراموشی انتخابی + آرشیو فراموش‌شده‌ها | ✅ | `forget`, `archive` | همان |
| پیش‌بینی تغییر انرژی از رویدادهای مشابه | ✅ | `predict`, `recall` | `test_prediction_uses_similar_episodes` |
| حافظه ساختاری (آمار نتیجه‌ها) | ✅ | `structural`, `structural_summary` | `test_structural_summary` |
| حافظه مکانی محدود (شمارش بازدید) | ✅ | `record_visit`, `visit_count` | `test_visits_are_bounded` |
| تغذیه حسگرهای حافظه‌ای به همه معماری‌ها | ✅ | `entity/organism.py` | `test_organism_memory_sensors_and_growth` |
| ذخیره/بازیابی حافظه با موجود | ✅ | `to_dict/from_dict` | `test_organism_memory_survives_serialization` |
| برنامه‌ریزی چندمرحله‌ای بر روی مدل داخلی شبکه | ✅ | `cognition/planning.py` | `tests/test_v04_planning.py` |
| حافظه بلندمدت سلسله‌مراتبی | ✗ | — | خارج از این نسخه |

### ۴.۳ سنجش (بخشی از ۰.۶)

| قابلیت | وضعیت | محل کد | آزمون |
|---|---|---|---|
| ۶ خانواده تکلیف: ادراک، چندمرحله‌ای، منابع کم، محیط متغیر، بازگشت تأخیری، تعمیم | ✅ | `evaluation/benchmark.py` | `tests/test_v08_evaluation.py` |
| جهان یکسان/بذر ثابت برای مقایسه منصفانه | ✅ | `_build` + `run_task` | `test_same_seed_is_reproducible_in_outcome` |
| سنجش موفقیت، انرژی، بقا | ✅ | `run_task` | `test_every_task_produces_measured_run` |
| سنجش CPU، زمان دیوار، اندازه معماری، اندازه حافظه | ✅ | `run_task` | همان |
| تعمیم به جهان دیده‌نشده | ✅ | تکلیف `generalization` | `test_evaluate_reports_costs_and_generalization` |
| پایداری و مقایسه چند معماری | ✅ | `evaluate_architecture`, `compare_architectures` | `test_compare_architectures` |
| کشف قاعده (یادگیری زمینه→عمل) و آزمون اجتماعی | ✅ | `cognition/rule_learning.py`, `evaluation/benchmark.py` | `tests/test_v06_rule_social.py` |
| ارزیابی علمی کامل بدون بیش‌برازش | ◐ | — | هشت تکلیف و ۳ بذر؛ همچنان ساده |

### ۴.۴ سایر نسخه‌ها

| نسخه | وضعیت واقعی |
|---|---|
| ۰.۴ | ✅ حافظه کاری/رویدادی/ساختاری/پیش‌بینی + برنامه‌ریزی چندمرحله‌ای و مدل داخلی شبکه |
| ۰.۵ | ✅ اشیا (دیوار/کلید/دروازه)، روابط علت‌ومعلولی، قوانین پویا (`object_gate_ticks`) |
| ۰.۶ | ✅ هشت خانواده تکلیف شامل کشف قاعده و آزمون اجتماعی |
| ۰.۷ | ✅ فراشناخت (آزمایش/پذیرش/بازگشت) و ایزوله پروسه‌ای با گارد؛ سقف حافظه و جداسازی هسته‌ای ✗ |
| ۰.۸ | ✅ Multiverse، شاخه/مقایسه/انتقال/ذخیره؛ زمان‌بندی موازی واقعی نه |

**معیار پذیرش ۰.۸ به‌طور کامل محقق نشده است:** استقلال جهان‌ها، شاخه، مقایسه، انتقال کنترل‌شده و تاریخچه آزمون شده‌اند؛ اما «یادگیری و حافظه واقعی» فقط در سطح حافظه رویدادی/پیش‌بینی و برنامه‌ریزی شبکه‌ای است و «ارزیابی علمی ۸گانه» هنوز ساده است.

### ۴.۵ فراشناخت و ایزوله‌سازی (۰.۷)

| قابلیت | وضعیت | محل کد | آزمون |
|---|---|---|---|
| تغییر سازوکار پایه با جایگزینی نوع معماری | ✅ | `cognition/metacognition.py::propose_replacement` | `tests/test_v07_metacognition.py` |
| جهش ساختاری با آزمایش | ✅ | `propose_variant` | همان |
| آزمایش نامزد در جهان کلون‌شده، بدون تغییر جهان واقعی | ✅ | `_clone`, `_measure` | `test_candidate_is_experimented_in_a_clone_not_the_real_world` |
| آستانه بهبود و رد نامزد ضعیف/مساوی | ✅ | `propose` | `test_worse_candidate_is_rejected_without_mutation`, `test_equal_candidate_is_rejected` |
| شکست آزمایش → رد، نه سقوط | ✅ | `propose` | `test_failed_experiment_rejects_and_keeps_original` |
| اعمال تراکنشی و بازگشت کامل در خطا | ✅ | `_restore` | `test_apply_failure_rolls_back_exactly` |
| بازگشت دستی آخرین تغییر پذیرفته‌شده | ✅ | `rollback` | `test_full_rollback_returns_the_original_base_mechanism` |
| تاریخچه/لاگ تصمیم‌ها | ✅ | `history` | `test_history_is_bounded` |
| پروسه ایزوله برای اجرای تصمیم | ✅ | `security/sandbox.py`, `security/worker.py` | `tests/test_v07_security.py` |
| مسدودسازی فایل، فرایند، شبکه، کتابخانه بومی و import پویا | ✅ | `security/guard.py` | شش آزمون probe |
| توقف/کراش کودک بدون آسیب به والد | ✅ | `SecuritySandbox` | `test_hang_is_stopped_by_timeout`, `test_crash_is_contained` |
| دایرکتوری موقت، محیط حداقلی و سقف خروجی | ✅ | `_environment`, `max_output` | `test_working_directory_is_temporary` |
| جداسازی هسته‌ای/کاربر جداگانه/سقف حافظه | ✗ | — | خارج از دامنه؛ گارد پایتون و پروسه است |
| فراخوانی خودکار فراشناخت بدون دخالت خالق | ✗ | — | فعلاً درخواستی/دستی است |
| اجرای پلاگین ناشناخته پیش از نصب گارد | ◐ | — | بارگذاری پلاگین اعتمادشده فرض می‌شود؛ معماری‌ها داده‌اند |

**دامنه ایزوله:** مرز پروسه + گارد audit + timeout + دایرکتوری موقت. این یک sandbox هسته‌ای نیست؛ همان کاربر اجرا می‌شود و کد بومی می‌تواند در اصل گارد پایتون را دور بزند (اگرچه `ctypes` مسدود است).

---



## ۶. نسخه ۰.۱۴ — حافظهٔ کوتاه‌مدت قابل‌تکامل (STM)

| قابلیت | وضعیت | محل کد | آزمون |
|---|---|---|---|
| بانک اسلات STM پایدار بین تیک‌ها در مغز open | ✅ | `cognition/open_net.py` | `tests/test_v014_stm.py` |
| جهش اندازه / decay / اتصال خواندن‌نوشتن | ✅ | `grow_stm`, `shrink_stm`, `perturb_stm_decay` | همان |
| هزینهٔ انرژی اسلات‌ها از راه brain cost (نه پاداش) | ✅ | `core/open_evolution.py` | همان |
| ذخیره/بارگذاری اسلات‌ها | ✅ | `to_dict` / `from_dict` | همان |
| مشاهده در پنل تکامل آزاد و ارتباط | ✅ | `god_mode/interface.py` | GUI |
| بدون جفت‌شدن با fitness/انتخاب | ✅ | — | `test_stm_not_used_for_selection` |

جزئیات: `docs/stm_v0.14.md`.



## ۷. نسخه ۰.۱۵ — زیرلایهٔ هوش (فیزیک)

| قابلیت | وضعیت | محل کد | آزمون |
|---|---|---|---|
| سر پیش‌بینی + خطای mismatch | ✅ | `cognition/open_net.py` | `tests/test_v015_substrate.py` |
| push/mark/carry/share/teach | ✅ | `entity/organism.py`, `world/traces.py` | همان |
| مشاهده بدون انتخاب | ✅ | `open_observation_stats` | `test_metrics_not_in_selection_path` |
| فشار config / natal STM | ✅ | `config.json`, `core/engine.py` | همان |

## ۸. نسخه ۰.۱۶ — چنبره، بوم‌شناسی پایدار، مشاهده

| قابلیت | وضعیت | محل کد | آزمون |
|---|---|---|---|
| جهان چنبره‌ای (torus / bounded / reflective) با هندسهٔ پیچنده در همهٔ حس‌ها و فیزیک | ✅ | `world/topology.py` و مصرف‌کننده‌ها | `tests/test_v016_torus_ecology.py` |
| حلقهٔ سیگنال پیچیده در رابط | ✅ | `god_mode/interface.py` | همان |
| لکه‌های غذای پایدار: بازرویش موضعی، فصل، کوچ، فاسدشدن | ✅ | `world/ecology.py` | همان |
| جمعیت بزرگ‌تر حالت آزاد (۱۰۰×۱۰۰، ۴۰، ۳۰۰، ۵۰۰) | ✅ | `open_overrides` | همان |
| گارد صریح: بدون کف گونه / پذیرش فرزند / تنوع در حالت آزاد | ✅ | `core/engine.py` | همان |
| حذف پاداش پنهان «جبران انرژی والد» | ✅ (پیش‌فرض خاموش) | `open_parent_energy_topup` | همان |
| معیار مشاهده: لبه، H/e^H، خواندن/نوشتن STM، پیش‌بینی ÷ پایه، سیگنال–پاسخ | ✅ فقط مشاهده | `core/observation.py` | همان |
| تولیدمثل خودکار بدون خروجی مغز | ⚠️ نیست؛ در ۲ از ۳ اجرای ۲۰هزارتیکی هیچ تولدی رخ نداد | `open_reproduce_gate` | — |

## ۹. نسخه ۰.۱۶.۱ — شکافت فیزیکی

| قابلیت | وضعیت | محل کد | آزمون |
|---|---|---|---|
| شکافت با آستانهٔ انرژی (بدون گیت مغز) | ✅ پیش‌فرض باز | `core/engine.py`, `open_fission_energy` | `tests/test_v0161_physical_fission.py` |
| تقسیم انرژی نصف/نصف (پايسته) | ✅ | `open_fission_child_fraction` | همان |
| گیت مغز اختیاری | ✅ خاموش به‌صورت پیش‌فرض | `open_brain_reproduce` | همان |
| سقف جمعیت جلوی شکافت | ✅ | `max_organisms` | همان |

## ۱۰. نسخه ۰.۱۷ — یک موجود یادگیرنده (single_learner)

| قابلیت | وضعیت | محل کد | آزمون |
|---|---|---|---|
| فقط یک موجود، بدون تولد | ✅ | `core/single_learner.py` | `tests/test_v017_single_learner.py` |
| پاداش Δانرژی + درد/لذت، مرگ منفی (فقط این حالت) | ✅ | `_sl_reward` | همان |
| قاعدهٔ سه‌عاملی با ردّ واجد شرایط و خط پایه | ✅ | `cognition/sl_net.py` | همان (جهت وزن، بازی نمونه) |
| تولد دوباره با وزن‌های یادگرفته + جهش | ✅ | `_sl_respawn` | همان |
| دکمهٔ لذت/درد، سه الگوی پالس، نقطهٔ حضور چنبره‌ای | ✅ | `world/sl_world.py`, `god_mode/sl_panel.py` | همان |
| سه صدا، نمایش در فهرست و نقشه | ✅ | همان | همان (GUI) |
| سنگ/چوب، دیوار، پناهگاه، دانه، شکارچی | ✅ | `world/sl_world.py`, `world/environment.py` | همان |
| چشم پرتویی با جهش چشم | ✅ | `cast_rays`, `EYE_BOUNDS` | همان |
| دوربین، زوم، نقشهٔ کوچک | ✅ | `god_mode/sl_panel.py` | همان (GUI، ≥3.9) |
| نبود قاعدهٔ رفتاری دست‌نوشته | ✅ | — | `test_no_behavior_rules_exist` |

## ۱۱. نسخه ۲.۰.۰-alpha — ARTIM v2

| قابلیت | وضعیت | محل کد | آزمون |
|---|---|---|---|
| هستهٔ بازگشتی + مدل جهان + کنجکاوی | ✅ | `cognition/v2/brain.py` | `tests/test_v2_brain.py` (بررسی گرادیان، کنجکاوی) |
| بازیگر-منتقد n-گامی، BPTT کوتاه | ✅ | همان | زنجیرهٔ TD، نشانهٔ تأخیری |
| یادگیری رسیدن به غذا بهتر از تصادفی | ✅ | `core/v2_runner.py` | `tests/test_v2_world.py` |
| جهان پله‌ای L0–L4 با پیشروی خودکار/دستی | ✅ | `world/v2_world.py` | همان |
| کانال ۸ نماد (حس + ارسال) | ✅ | همان | همان |
| ارث وزن بدون نویز / ژنوم جهش‌یافته | ✅ | `core/v2_runner.py` | همان |
| نبود رفتار دست‌نوشته | ✅ | — | `test_no_hand_coded_behaviour` |
| حالت‌های قدیمی بدون numpy | ✅ | import تنبل | `test_old_modes_do_not_import_numpy` |
| زبانهٔ v2 در رابط | ✅ | `god_mode/v2_panel.py` | `test_gui_v2_tab` (≥3.9) |

## ۱۲. نسخه ۲.۰.۰-alpha.2 — ماندگاری

| قابلیت | وضعیت | محل کد | آزمون |
|---|---|---|---|
| لنگر وزن کند (کشش به سمت میانگین) | ✅ | `cognition/v2/brain.py` (`consolidate`) | `tests/test_v2_retention.py` |
| بازپخش منتقد/مدل جهان، کاهش lr، کف آنتروپی | ✅ | همان | آزمون‌های v2 |
| هزینهٔ نماد + بایاس «هیچ» | ✅ | `world/v2_world.py`، `symbol_none_bias` | همان |
| پیشروی سخت‌گیرانه + برگشت سطح | ✅ | `core/v2_runner.py` | همان |
| ردّ نماد انسان ۶۰ تیکی با کاهش | ✅ | `world/v2_world.py` | همان |

## ۱۳. نسخه ۲.۰.۰-alpha.3 — زمینه‌مندی نماد

| قابلیت | وضعیت | محل کد | آزمون |
|---|---|---|---|
| پنهان کردن حضور انسان (پرچم) | ✅ | `world/v2_world.py` | `tests/test_v2_symbol_grounding.py` |
| غذای تأخیری + پروتکل آزمون نماد (و وارونه) | ✅ | `core/v2_symbol_test.py` | همان |
| TD(λ) و پنجرهٔ ۲۴ | ✅ | `cognition/v2/brain.py` | همان (تشخیص دو نماد) |
| L1 آسان‌تر (پارامترهای جهان) | ✅ | `world/v2_world.py` | همان |

## ۵. نتیجه آزمون‌ها

```
py -3 -m unittest discover -s tests -t .
Ran 193 tests in 4.327s
OK
```

جزئیات و اندازه‌گیری منابع: `docs/TEST_LOG.md` · مقایسه‌ها: `docs/comparison_v0.1_v0.2.md`، `docs/comparison_v0.2_v0.3.md` و `docs/comparison_v0.3_v0.8.md` · گزارش فنی: `docs/report_v0.1_to_v0.8.md`.
