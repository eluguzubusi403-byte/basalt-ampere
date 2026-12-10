# پورت Basalt برای Ampere (سری ۳۰، sm_86)

[English](README.md) | **فارسی**

> **بازالت، دوباره روشن - این بار روی Ampere.**
>
> موتور استنتاج محلی برای مدل‌های زبانی بزرگ؛ حالا روی **RTX 3060** و **RTX 3060 Ti** - دو کارت مصرفی که قرار نبود یک مدل ۳۵B را حمل کنند.
>
> ۱۹.۶ گیگابایت وزن. ۶۲ گیگابایت رم. ۹۰ توکن بر ثانیه. بدون ابر.

![Platform](https://img.shields.io/badge/tested%20on-Ubuntu%20x86--64-orange)
![GPU](https://img.shields.io/badge/GPU-RTX%2030%20series%20(Ampere%20sm__86)-76B900?logo=nvidia&logoColor=white)
![Models](https://img.shields.io/badge/validated%20models-2-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**این مخزن چیست:** یک snapshot از سورس Basalt به‌همراه پورت Ampere (sm_86). پروژه بالادستی - فهرست مدل‌ها و همه ویژگی‌ها - در [`README.upstream.md`](README.upstream.md) است؛ این صفحه سند خود پورت است: چه چیزی اندازه‌گیری شد، چه چیزی عوض شد و مرزهای صادقانه کجاست. گزارش کامل پورت: [`docs/ampere/README.md`](docs/ampere/README.md).

## روی کدام کارت‌ها اجرا می‌شود - سری ۳۰ و سری ۵۰؟

**هر دو.** پورت فقط sm_86 را اضافه می‌کند و چیزی را حذف نمی‌کند، بنابراین همین پروژه هم روی کارت‌های Ampere قدیمی‌تر و هم روی Blackwell جدیدتر اجرا می‌شود:

| کارت | معماری | وضعیت با این پروژه |
|---|---|---|
| **سری RTX 30** (3060، 3060 Ti، 3080 و…) | Ampere، sm_86 | ✅ تست شده - فقط Ubuntu، با دو پک مدل (`Qwen4-35B-A3B` و `Qwen3.8-Flash-Next`) |
| **سری RTX 50** (5060، 5070، 5080، 5090) | Blackwell، sm_120 | ✅ انتظار می‌رود کار کند - همان هدف اصلی Basalt است |

- **سری ۵۰:** مسیرهای مخصوص sm_120 (FP8 MMA بومی، TMA، PDL) دست‌نخورده‌اند؛ پورت فقط گاردهای زیر sm_90 را باز کرده است. روی کارت ۵۰ سری از بیلد اصلی/بالادستی استفاده کنید.
- **سری ۳۰:** `cmake/target_arch.cmake` حالا sm_86 را هم دارد و پورت روی این معماری اعتبارسنجی شده است.
- همان پک‌های مدل `.basalt` روی هر دو نسل کار می‌کنند (NVFP4 روی Blackwell بومی است).
- صادقانه: این پورت روی کارت ۵۰ سری **تست نشده** (جعبه تست 3060 + 3060 Ti است) و ویندوز روی Ampere هم تست نشده. برای معماری همان ماشینی که اجرا می‌کنید build بگیرید (sm_86 یا sm_120).

## مشخصات فنی

| | |
|---|---|
| کارت‌های گرافیک | NVIDIA GeForce **RTX 3060 12 GB** + **RTX 3060 Ti 8 GB** - Ampere، sm_86، هر کدام ۲۸ SM |
| PCIe | **Gen3 x16** (پهنای باند اندازه‌گیری‌شده host-to-device: 11.0 GB/s) |
| CPU | 2x Intel Xeon E5-2680 v4 - ۲۸ هسته فیزیکی / ۵۶ رشته، AVX2، بدون AVX-512 |
| RAM | **۶۲ GiB** - کوچک‌تر از پک 86.8 GB مدل Qwen3.8، به همین دلیل expertهای آن مدل از دیسک استریم می‌شوند |
| ذخیره‌سازی | NVMe SSD با خواندن اندازه‌گیری‌شده ~2.4 GB/s |
| سیستم‌عامل | **فقط Ubuntu x86-64** - ویندوز روی Ampere تست نشده |
| CUDA | toolkit 13.5 (`/usr/local/cuda-13.5`) |
| محدودیت توان GPU | 170 W |
| پک‌های مدل اعتبارسنجی‌شده | `Qwen4-35B-A3B-NVFP4` (34.4 GB) و `Qwen3.8-Flash-Next` (`IQ3_S` 86.8 GB / `UD-IQ3_XXS` 87.6 GB) |
| تست نشده | ویندوز، بیش از ۲ کارت، حالت tensor، کارت ۵۰ سری |

## وضعیت در یک نگاه

| | |
|---|---|
| لود پک ۱۹.۶ GiB روی sm_86 | بله |
| Prefill (pp128) | 268 t/s تک‌کارت، 377 t/s دو کارت (peer) |
| Decode (conv) | 87 t/s تک‌کارت، تا 95 t/s دو کارت (Ti به‌عنوان کارت اصلی، peer) |
| تست‌های parity کرنل‌ها | سبز (به‌جز یک تست که باینری ندارد) |
| چند کارت | peer و split؛ tensor برای این مدل build نشده |

## بنچمارک‌ها

![Single-stream decode](docs/img/bench-single.png)

![Serving throughput](docs/img/bench-serving.png)

اعداد کامل‌تر (از `docs/ampere/BENCHMARKS_AND_USAGE.md`، اندازه‌گیری با `basalt-bench -p 128 -t conv -r 3 --seed 1`):

| سناریو | نتیجه |
|---|---|
| تک‌استریم، ۲ کارت (Ti اصلی، peer) | **90 +/- 4 t/s** decode، پذیرش draft 66.6% |
| تک‌استریم بدون speculation | 48 t/s (~۱.۹ برابر بهبود با speculative decoding) |
| تک کارت: RTX 3060 12 GB | 78 t/s |
| تک کارت: RTX 3060 Ti 8 GB | 67 t/s |
| Serving، 16 اسلات @ 8192 | ~240 t/s مجموع (62.7 t/s انتها‌به‌انتها wall) |
| Serving، 32 اسلات @ 4096 | ~253 t/s مجموع (88.6 t/s wall) |
| ظرفیت context (درخواست ۱M توکن) | 238,080 سلول با fp16 KV، 527,616 با int8، 947,200 با q4_0 |

نکته مهم: سرعت decode با محل قرارگیری expertها نوسان می‌کند (hit rate بین ۶۵.۹٪ تا ۹۶.۶٪ دیده شد و decode بین ۶۵ تا ۸۴ t/s روی همان دو کارت). هر عدد decode را همراه hit rate‌اش (`--decode-timing`) بخوانید.

### Qwen3.8-Flash-Next (IQ3_S، 86.8 GB - حالت streaming)

دومین پک اعتبارسنجی‌شده. این مدل از RAM ماشین بزرگ‌تر است، پس سردترین expertها در فایل می‌مانند و هنگام decode استریم می‌شوند - این همان حالت streaming است، نه حالت Qwen4. با `basalt-bench -p 128 -t conv -r 3 --seed 1`:

| حالت | pp128 (t/s) | decode conv (t/s) |
|---|---:|---:|
| ۱ کارت - RTX 3060 12 GB | 110 +/- 3 | 34 +/- 0 |
| ۱ کارت - RTX 3060 Ti 8 GB | 80 +/- 2 | 29 +/- 0 |
| ۲ کارت - 3060 اصلی، peer | **115 +/- 4** | **38 +/- 0** |
| ۲ کارت - 3060 اصلی، split | 77 +/- 2 | 34 +/- 0 |
| ۲ کارت - Ti اصلی، peer | 99 +/- 3 | 37 +/- 0 |
| ۲ کارت - Ti اصلی، split | 78 +/- 3 | 34 +/- 0 |
| ۲ کارت - tensor | رد شد ("not built") | - |

بهترین حالت روی این جعبه برای Qwen3.8: `peer` با 3060 به‌عنوان کارت اصلی. بهبود دوکارتی در مقایسه با Qwen4 کم است، چون مسیر تغذیه expertها در هر اندازه batch اشباع می‌شود.

### مقایسه Strata و Basalt روی همان پک از طریق HTTP (Qwen3.8-Flash-Next IQ3_S)

A/B روی همان ماشین (RTX 3060 12 GB + RTX 3060 Ti 8 GB، 62 GiB RAM)، همان پک و همان context 8K، هر دو از طریق API سازگار با OpenAI. هارنس: chat completion استریمی، پرامپت حدود ۴۰۰ توکن، `max_tokens=400`، ۵ اجرا در 8K و ۳ اجرا در 256K؛ میانه‌ها:

| موتور | سقف context | decode (میانه) | TTFT (میانه) | TTFT اولین درخواست |
|---|---:|---:|---:|---:|
| Strata | 8K | **45.8 t/s** | 0.18 ثانیه | 3.41 ثانیه |
| Basalt | 8K | 37.3 t/s | 0.31 ثانیه | 3.50 ثانیه |
| Strata | 256K | 35.3 t/s | 0.22 ثانیه | 3.45 ثانیه |

در context یکسان 8K، Strata حدود ۲۳٪ سریع‌تر از Basalt decode می‌کند (45.8 در برابر 37.3 t/s) و TTFT پس از warmup مشابه است. ردیف 256K همان سرور با سقف context 256K است (پرامپت تست کوتاه است): بالا بردن سقف حدود ۲۳٪ از سرعت decode را می‌گیرد (45.8 -> 35.3 t/s). decode در Basalt با جایگیری expertها نوسان دارد - یک نمونه ۳ اجرایی میانه 25.6 t/s داد و نمونه ۵ اجرایی 37.3 t/s، پس با این پراکندگی بخوانید. هر دو موتور از هر دو کارت استفاده کردند (Strata: Ti اصلی، 3060 helper؛ Basalt: peer، 3060 اصلی - بهترین حالت این پک در ماتریس بالا).

### درخواست‌های همزمان به سبک ایجنت (Qwen4-35B-A3B)

هر درخواست یک turn واقعی ایجنت OpenBot است: system prompt با قواعد تیم، دو اسکیمای تابع (`get_market_price`، `read_journal`) و یک تسک کوتاه داده ترید، حداکثر ۳۰۰ توکن خروجی. سرور: ۲ اسلات.

| درخواست همزمان | توکن خروجی | زمان | مجموع |
|---:|---:|---:|---:|
| ۲ | ۴۱۰ | ۸.۵ ثانیه | **۴۸.۵ tok/s** |
| ۴ | ۷۴۶ | ۲۰.۳ ثانیه | ۳۶.۷ tok/s |
| ۵ | ۱۰۱۰ | ۲۴.۳ ثانیه | ۴۱.۶ tok/s |

بهترین نقطه همان ۲ درخواست است: هر دو موازی اجرا می‌شوند و بقیه در صف می‌مانند. در این اجراها همه پاسخ‌ها tool call داشتند.

همان تست ۲ درخواستی روی تک کارت (context 8K):

| تنظیم | زمان | مجموع |
|---|---:|---:|
| ۲ کارت (split، 64K) | ۸.۵ ثانیه | **۴۸.۵ tok/s** |
| RTX 3060 12 GB تنها | ۳۷.۷ ثانیه | ۱۰.۹ tok/s |
| RTX 3060 Ti 8 GB تنها | ۳۵.۸ ثانیه | ۱۱.۵ tok/s |

## Build روی Ampere

```bash
cd basalt
cmake -S . -B build-sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=all
cmake --build build-sm86 -j 3 --target basalt
```

sm_86 از قبل در فهرست آرکیتکچر پروژه است (`cmake/target_arch.cmake`) و CUDA toolkit از طریق `CUDA_HOME`/`nvcc` پیدا می‌شود. جزئیات: [`docs/building.md`](docs/building.md).

## اجرا

```bash
export LD_LIBRARY_PATH=/usr/local/cuda-13.5/lib64

# بنچمارک (fixture استاندارد decode، ۳ تکرار، seed ثابت)
./bin/basalt-bench --model models/Qwen4-35B-A3B-NVFP4.basalt -p 128 -t conv -r 3 --seed 1 \
  -- --gpu 1,0 --gpu-mode peer

# سرویس (API سازگار با OpenAI روی پورت 8391)
CUDA_VISIBLE_DEVICES=0,1 ./bin/basalt serve --model models/Qwen4-35B-A3B-NVFP4.basalt \
  --gpu 1,0 --gpu-mode split --max-context 8192 --max-running 16 \
  --host 127.0.0.1 --port 8391
```

انتخاب `--gpu-mode` مهم است: **peer** برای یک استریم سریع‌تر، **split** وقتی چند درخواست هم‌زمان دارید. `--max-running` تعداد اسلات‌هاست.

## استفاده از API

سرور API سازگار با OpenAI (و یک endpoint به سبک Anthropic) را بدون API key صحبت می‌کند. شناسه مدل همان چیزی است که `/v1/models` برمی‌گرداند:

```bash
curl -s http://127.0.0.1:8391/v1/models

curl -s http://127.0.0.1:8391/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Explain a B-tree."}],
       "max_tokens":256,"temperature":0.6}'
```

با کلاینت پایتون OpenAI:

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8391/v1", api_key="none")
r = c.chat.completions.create(model="Qwen4-35B-A3B",
                             messages=[{"role": "user", "content": "Explain a B-tree."}])
print(r.choices[0].message.content)
```

از سیستم دیگر: سرور را با `--host 0.0.0.0` بالا بیاورید و `http://<server-ip>:8391/v1` را به‌عنوان base URL بدهید.

## پورت چه چیزی را تغییر داده

۲۷ فایل، +۱۲۷۰/−۷۴ خط؛ تا حد امکان محاسبات کرنل‌ها روی سخت‌افزاری که اجازه می‌دهد بیت‌به‌بیت با مرجع یکسان مانده است:

- **`hc_fp8_mix.cu`**: حذف گارد سراسری sm_90، حلقه cp.async به‌جای TMA، swizzle سمت staging، محدودیت occupancy و ~۱۰٪ decode بهتر.
- **`common.cuh`**: شبیه‌سازی `mma_fp8_e4m3` زیر sm_120 با دو MMA از BF16؛ PDL زیر sm_90 کامپایل نمی‌شود.
- **`hc_fused.cu`**: اصلاح `ldmatrix`، مبدأ ردیف وزن، کپی scale، barrier و گیت compute capability؛ روی sm_86 با `BASALT_HC_AMPERE=1`.
- **`moe_fp4.cu`**: حلقه TMA با cp.async و flag اشتراکی - parity بیت‌دقیق و ~۱۰٪ سریع‌تر (`BASALT_MOE_TMA=1` مسیر قدیمی).
- **`gdn_window.cu`**: رفع نوشتن از طریق null pointer در مسیر split روی Ampere.
- **`fused_gr.cu`**: dispatch پنجره‌ای FP8 برای A3B؛ خواندن وزن یک‌بار به‌ازای هر tile به‌جای هر توکن.
- **`record_layer.cpp`**: شاخه‌های verify فقط روی sm_90+ فورک می‌شوند (رفع deadlock متناوب روی Ampere) و ثبت join event.
- پشتیبانی: `narrow_bf16.cuh`, `pdl.hpp`, `cmake/target_arch.cmake` (افزودن sm_86).

شرح کامل هر تغییر: [`docs/ampere/README.md`](docs/ampere/README.md).

## تست‌های تأییدشده کرنل

| تست | نتیجه |
|---|---|
| `hc_fp8_mix_parity` | 0 mismatched window/token |
| `hc8_parity` | ok |
| `hc_fused_parity` | 0 differing window sizes، 0 stuck reads |
| `narrow_bf16_parity` | OK (0 failures) |
| `prefill_hc_up_mix_test` | PASSED |
| `prefill_fp4_test` | اجرا شد و بنچ خودش را چاپ کرد |
| `fp8_parity` | اجرا نشد: باینری در `build-sm86` نیست |

## محدودیت‌های شناخته‌شده

- FP8 MMA زیر sm_120 شبیه‌سازی می‌شود (دو MMA از BF16): ممکن است بیت‌های آخر با build ‏sm_90 تفاوت داشته باشد.
- شاخه‌های کناری verify روی Ampere خاموش‌اند (همان رفع deadlock).
- VRAM تنگ است: با مسیر serve گرم، ۵۱۱ MiB آزاد ماند.
- سرعت decode با محل expertها نوسان دارد (hit rate را همراه عدد بخوانید).
- استخر expert CPU سقف بعدی است؛ combine منتظر ردیف‌های لایه CPU می‌ماند.
- `--gpu-mode tensor` برای این مدل رد می‌شود ("not built").
- مسیرهای مخصوص sm_120 (FP8 MMA بومی، TMA، PDL) روی این جعبه اجرا نشده‌اند.

## مستندات

- [`docs/ampere/README.md`](docs/ampere/README.md) - گزارش کامل پورت: تست‌ها، تغییرات، پلی‌بوک چند کارتی
- [`docs/ampere/BENCHMARKS_AND_USAGE.md`](docs/ampere/BENCHMARKS_AND_USAGE.md) - بنچمارک‌ها، تنظیم knobها، ظرفیت context و اتصال API
- [`README.upstream.md`](README.upstream.md) - صفحه اصلی پروژه Basalt (بالادستی)
- [`docs/`](docs) - مستندات کامل موتور، پیکربندی و مدل‌ها

## اعتبار و مجوز

این کار بر پایه [Basalt](https://github.com/jesdga95/basalt) اثر Jesús Gulfo است، با مجوز MIT - فایل [`LICENSE`](LICENSE) حفظ شده است. تغییرات پورت Ampere در همین مخزن مستند شده‌اند.
