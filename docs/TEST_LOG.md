## 2.0.0-alpha.13 (no stones/wood, visible organisms, all-org stats, 4 predators)

`xvfb-run -a python3 -m unittest discover -s tests -t .` — Ran 291 tests, OK

New tests in `tests/test_v2_alpha13.py`: no stones/wood at any level, old save cleaned + blocked-neighbour obs slots zero, predators 2 -> 4 (also on load), per-organism counters/table, user lvl4 brain loads and runs.

## 2.0.0-alpha.12 (three organisms + communication)

New tests in `tests/test_v2_multi_org.py`: three-organism step, hearing inputs, shared food rule, group predator rule, together-eating pleasure, bio removed / bio file rejected, old brain zero-pad logits identical.

Bio brain tests removed with `cognition/v2/bio_brain.py`.

# Test log

## 2.0.0-alpha.11 (bio brain)

`python -m unittest discover -s tests`

| Python | Result |
|---|---|
| 3.13 | Ran 284 tests, OK |

Six new tests in `tests/test_v2_bio_brain.py` (act/learn, growth, save/load round trip, old v2 files stay v2, kind switch, clone).



## 2.0.0-alpha.4 (single-organism only)

`xvfb-run -a python -m unittest discover -s tests -t .`

| Python | Result |
|---|---|
| 3.13 | Ran 249 tests, OK |
| 3.8  | Ran 241 tests, OK (skipped=1: the GUI smoke class, because this machine's uv Python 3.8 Tk aborts the process when a Text/Entry widget is created under Xvfb; the test probes this in a child process) |

Smoke run: 50 000 v2 ticks, no exception, never more than one organism (~12 s).

Baseline before the removal (alpha.3): 425 tests OK on 3.13; the removed tests covered population, open mode, fission, species, multiverse, champions and the population GUI.

# گزارش اجرای آزمون‌ها — نسخه‌های ۰.۲ تا ۰.۱۱

## محیط

- تاریخ: ۲۰۲۶-۱۲-۰۷
- سیستم: Windows (win32)، ۶۴ بیت
- پایتون: 3.13.5
- کتابخانه خارجی: هیچ (فقط کتابخانه استاندارد)

## نسخه ۲.۰.۰-alpha.3 (زمینه‌مندی نماد)

```
Python 3.8  (numpy 1.24.4)  Ran 425 tests  OK (3 skipped)
Python 3.13 (numpy 2.5.5)   Ran 425 tests  OK
```

۴ آزمون تازه در `tests/test_v2_symbol_grounding.py`.

## نسخه ۲.۰.۰-alpha.2 (ماندگاری)

```
Python 3.8  (numpy 1.24.4)  Ran 421 tests  OK (3 skipped)
Python 3.13 (numpy 2.5.5)   Ran 421 tests  OK
```

۵ آزمون تازه در `tests/test_v2_retention.py`.

## نسخه ۲.۰.۰-alpha (ARTIM v2)

```
Python 3.8  (numpy 1.24.4)  Ran 416 tests  OK (3 skipped)
Python 3.13 (numpy 2.5.5)   Ran 416 tests  OK
```

۱۶ آزمون تازه در `tests/test_v2_brain.py` و `tests/test_v2_world.py`. آزمون‌های رابط روی ۳.۸ مثل قبل رد می‌شوند.

## نسخه ۰.۱۷.۰ (یک موجود یادگیرنده)

```
Python 3.8   Ran 400 tests  OK (2 skipped)
Python 3.13  Ran 400 tests  OK
```

۱۶ آزمون در `tests/test_v017_single_learner.py` (آزمون رابط روی ۳.۸ رد می‌شود، مثل قبل).

## نسخه ۰.۱۶.۱ (شکافت فیزیکی)

```
Python 3.8   Ran 384 tests  OK (1 skipped)
Python 3.13  Ran 384 tests  OK
```

۱۱ آزمون در `tests/test_v0161_physical_fission.py`.

## نسخه ۰.۱۶.۰ (چنبره و بوم‌شناسی)

```
Python 3.8   Ran 373 tests  OK (1 skipped: ساخت GUI در Tk روی 3.8 این ماشین abort می‌شود؛ روی 3.13 اجرا شد)
Python 3.13  Ran 373 tests  OK
```

۳۳ آزمون در `tests/test_v016_torus_ecology.py`.

## نسخه ۰.۱۵.۱ (جهان ملایم‌تر و لبهٔ نقشه)

```
Python 3.8   Ran 340 tests  OK (1 skipped: ساخت GUI در Tk روی 3.8 این ماشین abort می‌شود؛ روی 3.13 اجرا شد)
Python 3.13  Ran 340 tests  OK
```

۸ آزمون در `tests/test_v0151_gentle_edges.py`.

## نسخه ۰.۱۵.۰ (زیرلایهٔ هوش)

```
Python 3.8   Ran 340 tests  OK
Python 3.13  Ran 340 tests  OK
```

۱۱ آزمون در `tests/test_v015_substrate.py`.

## نسخه ۰.۱۴.۰ (حافظهٔ کوتاه‌مدت)

```
Python 3.8   Ran 340 tests  OK
Python 3.13  Ran 340 tests  OK
```

۸ آزمون در `tests/test_v014_stm.py`.

## نسخه ۰.۱۳.۰ (جهان پیشرفته)

```
Python 3.8   Ran 340 tests  OK
Python 3.13  Ran 340 tests  OK
```

۱۲ آزمون در `tests/test_v013_rich_world.py`.

## نسخه ۰.۱۲.۰ (ارتباط)

```
Python 3.8   Ran 340 tests  OK
Python 3.13  Ran 340 tests  OK
```

۱۰ آزمون جدید در `tests/test_v012_communication.py`: حس همسایه، انتشار سیگنال و هزینهٔ انرژی، پالس انسان در حسگرها، نبود برازندگی در کد ارتباط، ذخیره/بارگذاری میدان سیگنال.

## نسخه ۰.۱۱.۰ (تکامل آزاد)

```
Python 3.8   Ran 340 tests  OK
Python 3.13  Ran 340 tests  OK
```

۲۲ آزمون جدید در `tests/test_v011_open_evolution.py`: جهش در هر تولد، نبود هدف در کد، یک گونهٔ بنیان‌گذار، ریشهٔ واحد شجره، تکثیر طولانی‌عمرترین، آمار دوره و CSV، تعیین‌پذیری با بذر صریح، بذر تازه به‌صورت پیش‌فرض، ذخیره/بارگذاری، کنترل‌ها و تنظیمات.
آزمون دستی رابط (Xvfb): «شروع جهان تازهٔ تکامل آزاد» و ۴۰۰۰ تیک؛ نمودار و درخت گونه‌ها رسم شد؛ تصویر: `artim-review-shots/open-evolution.png`.

## نسخه ۰.۱۰.۰ (گونهٔ برتر، تولد دوباره، رنگ گونه‌ها)

```
Python 3.8   Ran 269 tests  OK
Python 3.13  Ran 269 tests  OK
```

آزمون دستی رابط (Xvfb): زبانهٔ «گونهٔ برتر» باز شد؛ «ذخیرهٔ گونهٔ برتر»، «انتخاب به‌عنوان بذر نسل بعد» و «شروع نسل جدید از گونهٔ برتر» اجرا شدند؛ انقراض اجباری → دوره ۲ و تولد دوباره از بذر ذخیره‌شده؛ تصویر: `artim-review-shots/colors.png`.

## نسخه ۰.۹.۰ (تکامل)

```
Python 3.8.20   Ran 249 tests  OK
Python 3.13.5   Ran 249 tests  OK
```

سنجش تکامل قبل/بعد و آزمون حذفی: `docs/evolution_v0.9.md`. آزمون دستی رابط زیر Xvfb: پنجره ساخته شد، شبیه‌سازی اجرا شد و خطوط آمار تکامل نمایش داده شدند.

## نسخه ۰.۸.۱ (اصلاحات پس از بازبینی)

- تاریخ: ۲۰۲۶-۱۲-۰۷؛ سیستم: Linux x86_64 (با Xvfb برای رابط Tkinter). ویندوز در این اجرا آزمون نشد؛ CI گیت‌هاب (`ci/github-actions-tests.yml` (انتقال به `.github/workflows/tests.yml` لازم است؛ توکن push اجازه ساخت workflow نداشت)) آن را اجرا می‌کند.
- دستور: `xvfb-run -a python -m unittest discover -s tests -t .`

```
Python 3.8.20   Ran 225 tests  OK
Python 3.9.25   Ran 225 tests  OK
Python 3.10.22  Ran 225 tests  OK
Python 3.11.18  Ran 225 tests  OK
Python 3.12.16  Ran 225 tests  OK
Python 3.13.5   Ran 225 tests  OK   (۱۹۵ آزمون پیشین + ۳۰ آزمون جدید)
```

### اجرای بلند ۱۰٬۰۰۰ تیک (بذر ۱، `species_floor=10`، آرشیو دیسک خاموش)

| تیک | قبل: dead_archive | قبل: RSS | بعد: dead_archive | بعد: شناسه‌های بایگانی | بعد: RSS |
|---|---|---|---|---|---|
| ۲٬۰۰۰ | ۲٬۰۷۷ | ۱۷۵ MB | ۵۰۰ | ۲٬۰۷۷ | ۷۱ MB |
| ۸٬۰۰۰ | ۱۷٬۳۷۲ | ۱٬۲۳۵ MB | ۵۰۰ | ۵٬۰۰۰ | ۸۹ MB |
| ۱۰٬۰۰۰ | ۲۲٬۵۲۴ | ۱٬۵۸۷ MB | ۵۰۰ | ۵٬۰۰۰ | ۹۳ MB |

جمعیت و ژنئالوژی در دو اجرا یکسان بود (جمعیت ۱۹۷ در تیک ۱۰٬۰۰۰؛ ژنئالوژی با سقف ۲۰٬۰۰۰)؛ فقط ساختارهای بی‌کران حذف شدند. زمان اجرا تقریباً یکسان است (≈۲۰۷ ثانیه).

### بقای جمعیت (۱۰۰۰ تیک، ۳ بذر)

بدون کف گونه (`species_floor=0`) همه معماری‌ها در ۷۰–۵۰۰ تیک منقرض شدند؛ با `species_floor=10` در هر ۱۲ اجرا جمعیت زنده ماند.

### آزمون دستی رابط (Xvfb)

پنجره ساخته شد، ۴۲ تیک اجرا شد، دو خطای تزریق‌شده در `advance_world` ثبت و در پنل وضعیت نشان داده شد و حلقه بعد از آن ادامه داد.

## نسخه ۰.۷ (لایه افزوده‌شده)

دستور:

```
py -3 -m unittest discover -s tests -t .
```

نتیجه واقعی (شامل کل مجموعه):

```
Ran 193 tests in 4.327s

OK
```

پوشش جدید ۰.۷:

- `tests/test_v07_metacognition.py` — آزمایش در clone، عدم تغییر جهان واقعی، پذیرش/رد با آستانه، شکست آزمایش، شکست اعمال و بازگشت دقیق، بازگشت دستی، تاریخچه محدود.
- `tests/test_v07_security.py` — تصمیم در worker جدا، مسدودسازی open/os/subprocess/socket/ctypes/import، CWD موقت، timeout، کراش و ادامه والد، دستور ناشناخته.

### اجرای نمایشی فراشناخت و ایزوله

```
real_world_tick_before_after: 0 0
real_world_population_before_after: 10 10
experiment_ms: 49.2
accepted: True | baseline: 135.0 | trial: 192.5 | threshold: 141.75
types: graph -> reflex
rollback: True | type: graph | exact: True
probe open       | blocked: True | SecurityViolation: blocked capability: open
probe os         | blocked: True | SecurityViolation: blocked capability: os.system
probe subprocess | blocked: True
probe socket     | blocked: True | SecurityViolation: blocked capability: socket.__new__
probe ctypes     | blocked: True | SecurityViolation: blocked capability: ctypes.dlopen
probe import     | blocked: True
probe cwd        | ok: True | cwd: ...\Temp\bazosho_iso_...
timeout: True | duration_ms: 418
crash contained: True | RuntimeError: intentional worker crash
```

تفسیر: آزمایش فراشناختی در ۴۹ms انجام شد، جهان واقعی صفر تیک جلو رفت و جمعیت ثابت ماند، نامزد با اختلاف معنادار پذیرفته شد و بازگشت، سریال‌شده معماری را دقیقاً برابر نسخه اول کرد. همه probeهای ممنوع مسدود شدند و هنگ/کراش در child مهار شد.

## نسخه ۰.۸ (سابقه)

دستور:

```
py -3 -m unittest discover -s tests -t .
```

نتیجه واقعی:

```
Ran 154 tests in 0.640s

OK
```

پوشش جدید ۰.۸:

- `tests/test_v08_memory.py` — ظرفیت کاری/رویدادی، فراموشی انتخابی با اهمیت، پیش‌بینی از رویداد مشابه، حافظه ساختاری، محدودیت بازدید، سریال‌سازی، حسگرهای حافظه در موجود.
- `tests/test_v08_multiverse.py` — استقلال تیک جهان‌ها، توقف، سرعت کسری، شاخه مستقل، ذخیره/بارگذاری، مقایسه، انتقال سازگار و سه حالت رد (قانون، بودجه، نبود منبع).
- `tests/test_v08_evaluation.py` — اجرای شش تکلیف، تکرارپذیری، تفاوت بذر با معماری بازتاب، هزینه‌ها و تعمیم، مقایسه معماری‌ها، تکلیف ناشناخته.

### اجرای نمایشی Multiverse و سنجش ۰.۸

```
worlds: [('جهان ۱','dbfda6d8'), ('جهان دوم','156cb3ce'), ('جهان سوم','0456bdf5')]
ticks: {'جهان ۱': 30, 'جهان دوم': 12, 'جهان سوم': 1}
branch: شاخه آزمایشی parent_tick 30 tick 35 source_tick 30
transfer accepted: True | reasons: []
source has organism: False | target has organism: True
law-mismatch transfer accepted: False | ['law energy_per_resource differs (organism=3, world=77)']
save/load: world_dbfda6d8.json | loaded tick: 30
tracemalloc current: 1.82 MB | peak: 2.89 MB
transfers logged: 2
eval graph success 0.0 gen 0.0 cpu_ms 40.799 mem_B 18713.444
eval reflex success 0.778 gen 0.667 cpu_ms 105.035 mem_B 30096.611
eval composite success 0.778 gen 1.0 cpu_ms 116.319 mem_B 30945.722
```

تفسیر: سه جهان با تیک‌های مستقل (۳۰/۱۲/۱) اجرا شدند؛ جهان سوم با سرعت ۰.۵ در دو چرخه یک تیک پیش رفت. شاخه از تیک ۳۰ جدا شد و تا ۳۵ رفت، در حالی که مبدأ روی ۳۰ ماند. انتقال سازگار انجام و انتقال با قانون متفاوت رد شد. ذخیره/بارگذاری تیک ۳۰ را حفظ کرد. سنجش تفاوت واقعی معماری‌ها را نشان داد.

### یافته مهم سنجش

در تکلیف ادراک با بذرهای ۰ تا ۳: گراف ۰ غذا، `rule_table` ۰، `state_machine` ۰؛ بازتاب ۱۱–۲۲ غذا و composite ۱۵–۴۰ غذا. گراف ۰.۱ جهت حرکت را به موتور وصل نمی‌کند و استارترهای declarative قبل از ورود به خانه غذا متوقف می‌شوند. این یک اشکال واقعی است که برای حفظ سازگاری تغییر نکرد؛ در `FEATURES.md` به‌عنوان B12 ثبت شد.

## نسخه ۰.۳

دستور:

```
py -3 -m unittest discover -s tests -t .
```

نتیجه واقعی:

```
................................................................................................................................
----------------------------------------------------------------------
Ran 128 tests in 0.184s

OK
```

پوشش جدید ۰.۳:

- `tests/test_v03_compatibility.py` — سطوح سازگاری، رد کانال خالی، حسگر ناموجود، سرریز بودجه
- `tests/test_v03_hybrid.py` — crossover گراف/قواعد/ماشین/بازتاب، داورهای composite، یادگیری وزن، سریال‌سازی، رد ناسازگاری، ارزیابی و رد کاندیدا
- `tests/test_v03_lineage.py` — تولد/مرگ، اجداد/نوادگان، درخت، نسل‌ها، تغییرات اخیر، محدودیت حافظه
- `tests/test_v03_species.py` — امضا، شمارش جمعیت، انقراض، تنوع، نمونه بازیابی
- `tests/test_v03_engine.py` — فرزند دووالدی composite، رد جفت ناسازگار، هزینه انرژی، حداقل گونه، تنوع، ذخیره/بازیابی، آرشیو مرگ
- `tests/test_v03_archive.py` — JSONL، تفکیک نوع، آرشیو غیرفعال، خط خراب، زمان آرشیو

## اجرای نمایشی زنجیره کامل ۰.۳

سناریو: ۴ موجود (۲ گراف، ۲ بازتاب)، انرژی ۱۰۰۰، شانس چندوالدی ۱.۰، آستانه ۵۰۰، ارزیابی فعال.

```
ms_per_tick 9.51 alive 27
types {'graph': 13, 'reflex': 12, 'composite': 2}
species 15 diversity 0.8686
two_parent [('composite', 'compositional'), ...]
rejections ['candidate resource intake below 50% of the best parent', ...]
genealogy {'nodes': 37, 'alive': 37, 'dropped_in_memory': 0, 'max_generation': 2, 'roots': 14}
archive 0 0 37
```

تفسیر: ترکیب ناهمگون گراف×بازتاب واقعاً رخ داد، ارزیابی پیش از پذیرش دو کاندیدا را رد کرد، و گونه‌ها/تنوع/شجره ثبت شدند. `archive` در این اجرا فقط شجره داشت چون مرگی رخ نداد.

## نسخه ۰.۲ (سابقه)

```
Ran 73 tests in 0.103s
OK
```

اندازه‌گیری منابع ۰.۲: ۲۱۰ موجود گراف، ۱۰۰ تیک → `ms_per_tick 18.946`، اوج حافظه پایتون ۳.۴۸ MB (`tracemalloc`). اندازه سریال‌شده معماری: گراف ۱۱۶۰، قواعد ۷۵۳، ماشین حالت ۵۸۲، بازتاب ۳۸۴ بایت. آزمایشگاه ۴ معماری × ۳ بذر × ۱۵۰ تیک: ۰.۰۳ ثانیه.

تفاوت عملکردی مشاهده‌شده در ۰.۲: بازتاب در جهان کوچک زنده ماند (+۲۶۲ انرژی، ۱۵۰ تیک) در حالی که گراف ارثی ۰.۱ (آستانه ۵ روی میانگین متحرک فاصله) در تیک ۵۰ مرد. این یافته مبنای آزمون‌های ۰.۶ است و در ۰.۲ دینامیک ارثی تغییر نکرد.

## محدودیت‌ها

- رابط Tkinter باز و بصری بررسی نشد؛ فقط import و وجود متدها آزمون شد.
- ایزوله‌سازی سیستمی وجود ندارد (فقط جداسازی خطا و بودجه)؛ ۰.۷.
- اجرای طولانی‌مدت (هزاران تیک) و رشد حافظه در این نسخه آزمون نشد.
- ارزیابی ۰.۸ شش تکلیف ساده با سه بذر است؛ کشف قاعده و آزمون اجتماعی ندارد و برای رتبه‌بندی علمی کافی نیست.
- Multiverse در یک پروسه و نوبتی اجرا می‌شود؛ موازی‌سازی واقعی آزمون نشد.
- پنجره Tkinter، زبانه جهان‌های موازی و دکمه‌های ۰.۷ باز و بصری بررسی نشدند؛ فقط import و وجود متدها.
- ۰.۴ (برنامه‌ریزی/مدل جهان)، ۰.۵ (اشیا/علت‌ومعلولی) و ۰.۶ (کشف قاعده/اجتماعی) کامل نیستند.
- ایزوله ۰.۷ سندباکس هسته‌ای نیست: همان کاربر، بدون Job Object/سقف حافظه؛ گارد audit پایتون با کد بومی قابل دور زدن است.
- فراشناخت خودکار نیست و آزمایش کلون در همان پروسه والد است؛ worker ایزوله فقط برای تصمیم/کد ناشناخته استفاده می‌شود.
- هیچ ادعایی درباره هوش یا برتری کلی یک معماری مطرح نیست.
- `archive/genealogy.jsonl` ساخته‌شده در آزمون‌ها پاک شد؛ در اجرای واقعی ساخته می‌شود.

## رفع اشکال تکرارپذیری جهان (بذر) — ۲۰۲۶-۱۲-۰۷

### مشکل واقعی که پیدا شد

`world/environment.py` موقع پرکردن منابع از `random` **سراسری** استفاده می‌کرد، نه از
اینجا که به آن پاس داده شده بود. نتیجه: دو `SimulationEngine` با **بذر یکسان** جهان
می‌شدند متفاوت، و مصرف جریان تصادفی انکولاسیون با تعداد منابع جابه‌جا می‌شد.
این با ادعای مستندات («جهان یکسان/بذر ثابت») در `FEATURES.md` و `README.md` نمی‌خواند.

### اصلاح

- `Environment` یک `rng` اختصاصی دارد (`__init__(..., rng=None)`؛ پیش‌فرض یک
  `random.Random()` محلی، تا پنل Tkinter هم متأثر نشود).
- `SimulationEngine` دو جریان مستقل دارد: `self.rng` برای تکثیر/جهش و
  `self.world_rng` (همین بذر) برای چیدمان منابع. این کار مصرف جریان تکثیر را با
  تعداد منابع جابه‌جا نمی‌کند.
- دو رگرسیون تست اضافه شد:
  - `tests/test_v02_engine.py::EngineTests::test_same_seed_reproduces_the_world`
  - `tests/test_v08_evaluation.py::EvaluationTests::test_same_seed_is_reproducible_in_outcome`
    (و `..._across_tasks`)

### نتیجه آزمون‌شده

```
Ran 195 tests in ~3.9s
OK

تکرارپذیری: بذر ۰..۵ → ۶ چیدمان منابع متمایز
بذر یکسان ۰..۷ × ۱/۵/۲۰ تیک → جهان، معماری و جمعیت یکسان
طرف سنجش (evaluation): نتیجه برای هر معماری × هر تکلیف × بذر تکرارپذیر است
```

### بررسی مکمل فراشناخت (۰.۷) پس از این اصلاح

استفاده از یک بذر ثابت برای کلون آزمایش، آزمون را به‌هم نمی‌ریزد: با ۳ تیک بازتاب و
گراف در همین بذر نتیجهٔ برابر می‌دهند (اینجا برای شانسی بودن می‌توان چنین بود)، اما
با ۳۰ تیک بازتاب واقعاً بهتر می‌ماند (۱۲۶ → ۱۶۵). پس مکانیزم آزمایش/پذیرش درست کار می‌کند
و رد شدن یک پیشنهاد، نتیجهٔ واقعی شانسی است نه باگ.

### محدودیت باقی‌مانده (واقعی)

- فیلدهای `cpu_ms` و `wall_ms` در `run_task` در تکرار متفاوت‌اند؛ این زمان‌سنجی
  اندازه‌گیری است، نه خروجی غیرقطعی. تست‌ها فقط نتیجه (خوردن/انرژی/موفقیت) را مقایسه می‌کنند.
- `god_mode/interface.py` هنگام «افزودن موجود» موقعیت موجود را با `random` سراسری
  انتخاب می‌کند؛ این یک کار دستی در پنل است و جزئیات جهان تصادفی‌شده در نمی‌آید.
