# Kodun izahı və şifahi müdafiəyə hazırlıq

Bu bələdçi hazır olan `tokenizer.py`, `model.py`, `train.py` və `generate.py` fayllarını izah edir. Göstərilən nəticələr repo-dakı `runs.csv` və `logs/` fayllarından götürülüb. İzahlardakı mümkün səbəblər eksperimentlərlə uyğun şərhlərdir; tək seed səbəb-nəticəni sübut etmir.

## `tokenizer.py` — bayt səviyyəli BPE

- `BPETokenizer.__init__` vocab ölçüsünü saxlayır və merge siyahısını yaradır. İlk 256 token bütün mümkün bayt dəyərləridir.
- `_apply_pair` verilmiş `(a, b)` cütlərinin üst-üstə düşməyən nümunələrini soldan sağa əvəz edir. Məsələn, `aaa` daxilində `aa` cütü ilk iki `a`-nı birləşdirir, sonuncu `a` qalır.
- `train` mətni UTF-8 baytlarına çevirir. Hər addımda `a * vocab_size + b` açarı ilə qonşu cütləri sayır; `numpy.bincount` və ilk maksimumu qaytaran `argmax` tezliyi ən böyük, bərabərlikdə isə `(a,b)` leksikoqrafik baxımdan ən kiçik cütü seçir.
- Yeni token ID-si `256 + merge_index` olur. Merge siyahısı həmin ID-nin hansı iki əvvəlki token-dən yarandığını saxlayır.
- `encode` bayt ID-lərindən başlayıb öyrənilmiş merge-ləri eyni ardıcıllıqla tətbiq edir. Mətn əvvəlcədən sözlərə və ya boşluqlara bölünmür.
- `decode` hər merge üçün birləşdirilmiş bayt ardıcıllığını qurur, ID-lərin baytlarını birləşdirir və UTF-8 kimi açır. Bu səbəbdən unicode və boş mətn də round-trip edir.
- `save`/`load` vocab ölçüsünü və merge cütlərini UTF-8 JSON faylında saxlayıb geri oxuyur.

## `model.py` — decoder-only GPT

- `GPTConfig` model ölçülərini və `use_pos_emb`/`post_ln` seçimlərini saxlayır; ölçü və head bölünməsi üçün sadə yoxlamalar edir.
- `CausalSelfAttention` bir qatı proyeksiya ilə Q, K, V-ni çıxarır, onları head-lərə ayırır, `QKᵀ / sqrt(head_size)` hesablayır və üçbucaqlı maska ilə gələcək token-lərin təsirini bağlayır. Softmax-dan sonra çəkilər V-yə tətbiq olunur və nəticə çıxış proyeksiyasından keçir.
- Cache aktivdirsə, diqqət modulu yeni K/V-ni əvvəlki K/V ilə birləşdirib qaytarır. Maskanın sorğu sətri cache uzunluğundan başlayır; buna görə tək yeni token əvvəlki token-ləri görə, gələcək token-ləri isə görə bilmir.
- `FeedForward` kanalları 4x böyüdür, tanh-ya yaxın GELU tətbiq edir, geri daraldır və dropout edir.
- `GPTBlock` Pre-LN rejimində əvvəl normallaşdırıb sonra residual əlavə edir. Post-LN rejiminde residual-dan sonra normallaşdırır.
- `GPT` token embedding-ə öyrənilən position embedding-i əlavə edir (A1-də yoxdur), bloklardan keçirir, final LayerNorm tətbiq edir və logits hesablayır.
- `lm_head.weight` token embedding-in eyni parametridir. Beləliklə giriş və çıxış embedding-ləri çəkiləri paylaşır; `num_params` eyni parametr obyektini iki dəfə saymır.
- `forward(idx, targets)` adi çağırışda məhz `(logits, loss)` qaytarır. `use_cache=True` olduqda üçüncü nəticə — hər qatın K/V cütləri — də qaytarılır. Position embedding üçün başlanğıc mövqeyi cache uzunluğundan götürülür.

## `train.py` — təlim və ölçmə

- `LOG_COLUMNS` və `RUN_COLUMNS` CSV başlıqlarını bir yerdə müəyyən edir.
- `learning_rate` addımı 1-dən sayır: warm-up zamanı `max_lr * step / warmup_steps`, sonra cosine schedule-i tətbiq edir və son addımda `0.1 * max_lr` verir.
- `make_optimizer` trainable parametrləri ölçülərinə görə bölür: `ndim >= 2` olanlara AdamW weight decay `0.1`, vektorlara və norm parametrlərinə `0.0`.
- `clip_grad_norm_manual` bütün gradient-lərin ümumi L2 normasını hesablayır və 1.0-dan böyükdürsə eyni miqyas əmsalı ilə kiçildir.
- `choose_device` CUDA-nı, sonra MPS-i, sonra CPU-nu seçir. Təlim başlamazdan əvvəl `torch.set_num_threads(os.cpu_count())` bütün CPU nüvələrini aktivləşdirir.
- `load_token_splits` mətni karakter sayı üzrə 90/10 bölür, tokenizer ilə hər hissəni encode edir və ID-ləri cache edir. Tokenizer train hissəsində əvvəlcədən öyrədildiyi üçün validation tokenizer-i öyrətmir.
- `_sample_windows` təsadüfi başlanğıc mövqelər seçir: `x` ardıcıl token-lər, `y` isə hər mövqedə bir addım sürüşdürülmüş hədəflərdir. Generator seed-ləri nəticəni təkrarlana bilən edir.
- `evaluate` modeli müvəqqəti `eval()` rejiminə keçirir və 50 validation batch-in orta loss-unu ölçür; sonra əvvəlki rejimi bərpa edir.
- `train_run` hər addımda loss, backward, manual clipping və AdamW update edir. Müəyyən edilmiş aralıqlarda train/validation loss-u CSV-yə yazır və validation nəticəsi yaxşılaşanda yalnız `state_dict` checkpoint-i saxlayır.
- `--smoke` dörd qısa addımla pipeline-ı yoxlayır və yalnız `scratch/`-ə yazır. `--benchmark` isə qısa isinmədən sonra optimizer addımlarının sürətini ölçür; əsas run cədvəlini dəyişmir.

## `generate.py` — mətn yaratma

- `filter_logits` logits-i temperature-a bölür, əvvəl top-k tətbiq edir, sonra softmax ilə renormalizasiya olunmuş paylanmada top-p nüvəsini seçir. Top-p üçün ehtimalları azalan sıra ilə yığır və threshold-a çatmaq üçün lazım olan ən kiçik token dəstini saxlayır.
- Temperature 0 olduqda `_sample_next` argmax seçir; temperature müsbət olduqda logits filtrlənir və `torch.multinomial` ilə token seçilir.
- `generate` prompt boşdursa, uzunluq context limitini aşırsa və ya sampling parametrləri yanlışdırsa `ValueError` verir.
- Cache ilə ilk çağırış prompt-u bütöv ötürür. Sonrakı çağırışlarda yalnız axırıncı token və əvvəlki qatların K/V cache-i ötürülür. Cache-siz rejim hər addımda bütün context-i yenidən hesablayır.
- Funksiya generation zamanı modeli `eval()` rejiminə salır və `finally` blokunda əvvəlki train/eval rejimini bərpa edir. `seed` veriləndə ayrıca PyTorch generator istifadə olunur.

## Özümü yoxlamaq üçün sual-cavab

**BPE-də tezlik bərabərdirsə hansı cüt seçilir?**  
Ən böyük saylı cüt; bərabərlikdə əvvəl kiçik `a`, sonra kiçik `b`. Məsələn, bütün cütlər bir dəfədirsə `(97,97)` `(97,98)`-dən əvvəl seçilir.

**Causal mask nəyi təmin edir?**  
Mövqe `t` üçün `t`-dən sonrakı key-lərin score-unu mənfi sonsuz edirəm. Softmax həmin mövqelərə sıfır ehtimal verir.

**Pre-LN ilə Post-LN fərqi nədir?**  
Pre-LN attention/MLP-yə girməzdən əvvəl normallaşdırır, Post-LN isə residual cəmdən sonra. M konfiqurasiyası Pre-LN istinaddır; A2 Post-LN-i sınayır.

**Weight tying nə verir?**  
Token embedding matrisindən çıxış logits-lərini hesablamaq üçün də istifadə olunur. Bu, parametr sayını azaldır və giriş-çıxış token təsvirlərini birlikdə öyrədir.

**KV cache və position offset niyə lazımdır?**  
Hər yeni token üçün əvvəlki K/V təkrar hesablanmır. Cache-in ardıcıllıq uzunluğu yeni token-in position embedding offsetini müəyyən edir.

**Top-k və top-p hansı ardıcıllıqla işləyir?**  
Top-k əvvəlcə mümkün tokenləri məhdudlaşdırır. Sonra həmin alt çoxluqda softmax yenidən normallaşdırılır və top-p kifayət edən ən kiçik token dəstini saxlayır.

**Son learning rate niyə `0.1 * max_lr` olur?**  
Cosine schedule-in minimumu 10% təyin edilib; buna görə son addımda learning rate sıfıra yox, həmin qiymətə enir.

**Niyə bütün parametrlərə weight decay tətbiq edilmir?**  
Matris çəkilərinə decay tətbiq olunur. Bias və LayerNorm-un birölçülü çəkiləri decay almayan ayrıca qrupa daxildir.

## Mənim run-larımdan görünən A1–A5 nəticələri

`runs.csv`-dəki ən yaxşı validation loss-lar: M=3.7551, A1=3.9222, A2=3.8090, A3=3.7548, A4=3.7817, A5=3.8078. Loss nə qədər aşağıdırsa, validation nəticəsi bir o qədər yaxşıdır.

- A1 position embedding olmadan M-dən 0.1671 yüksək loss aldı. Bu, mövqe məlumatının ardıcıllığı öyrənməyə kömək etməsi ilə uyğun gəlir.
- A2 Post-LN ilə M-dən 0.0540 yüksək oldu. Bu run-da Pre-LN bir qədər yaxşı nəticə verdi; tək seed səbəb-nəticəni sübut etmir.
- A3-də `max_lr=1e-2` nəticəsi M-ə çox yaxındır və loss 0.0003 aşağıdır. Bu run-da yüksək learning rate divergence yaratmadı.
- A4-də dropout=0 loss-u M-dən 0.0267 yüksəltdi. Bu seed və validation split-də dropout-un müəyyən qədər regularization verməsi mümkün izahdır; təkrar seed-lər olmadan bunu ümumiləşdirmək olmaz.
- A5-də block size 64 loss-u M-dən 0.0528 yüksəltdi. Daha qısa context-in əvvəlki mətndən daha az məlumat istifadə etməsi mümkün izahdır, amma bu, müşahidədən çıxarılan ehtimaldır.

Generation speedup ölçümü `logs/speedup_M.csv`-dədir: NVIDIA GeForce RTX 3050 Laptop GPU-da greedy cache-li variantın token/s sürəti cache-siz variantdan 1.1214 dəfə yüksək oldu.

## Day 4 hesabat və analiz faylları

### `bigram.py`

- Baseline modeli iki qonşu token ID-sinin train hissəsində neçə dəfə gəldiyini sayır. Add-one smoothing sıfır saylı cütlərə də ehtimal verir.
- Model validation token ardıcıllığında növbəti token ehtimalının orta mənfi log ehtimalını nats/token ilə hesablayır.
- Cədvəldə parametr sayı 1024 x 1024 say cədvəlinin ölçüsüdür; GPT çəkiləri ilə eyni öyrənmə üsulu deyil.

### `tools/train_tokenizer.py`

- Skript `data/input.txt` faylını UTF-8 kimi oxuyur, simvol sayına görə ilk 90% hissəni götürür və BPE tokenizer-i yalnız həmin hissədə öyrədir.
- Vocab ölçüsü 1024 olduğuna görə 768 merge gözləyir; nəticəni `tokenizer.json`-a yazır. Import zamanı işləməməsi üçün əsas əməliyyat `main()` daxilindədir.

### `tools/run_all.py`

- Queue M, S, L, A1-A5 sırası ilə işləyir; `runs.csv`-də artıq bitmiş ID-ləri ötürür.
- Worker-in öz PID-sini fayla yazır, çıxışını scratch loguna yönəldir və Windows-da system-required execution state istəyir. Aktiv ikinci queue varsa yenisini açmır.
- Bu maşında queue artıq tamamlanıb; həmin skript Day 4-də yenidən başladılmayıb.

### `tools/speedup.py`

- M konfiqurasiyasını və best checkpoint-i yükləyir, training hissəsindən 8 tokenlik prompt seçir və greedy rejimdə 120 token yaradır.
- Hər rejim üçün isinmə generation-u, sonra 5 təkrarın median vaxtını ölçür; CUDA seçilibsə ölçmədən əvvəl və sonra synchronize edir.
- Nəticəni `logs/speedup_M.csv`-ə yazır. Faktiki RTX 3050 ölçümündə cache 1.1214x speedup verdi.

### `configs/`, `runs.csv`, `logs/` və `ckpt/`

- Hər JSON konfiqurasiyası bir run ID və onun arxitektura/təlim seçimlərini müəyyən edir. A1-A5 yalnız qeyd edilmiş bir ablation parametrində M-dən fərqlənir.
- `runs.csv` hər bitmiş run üçün yekun nəticəni saxlayır. `logs/<run_id>.csv` isə eval aralıqlarındakı train/validation loss və learning rate-i göstərir; ən yaxşı checkpoint validation loss-a əsasən seçilir.
- `ckpt/<run_id>.pt` modelin yalnız `state_dict` çəkiləridir. Optimizer vəziyyəti və təlim məlumatı checkpoint-ə daxil deyil.
- `runs.csv`-də bigram üçün train loss və throughput tətbiq olunmadığından boş saxlanıb. Onları sıfır kimi yozmaq olmaz.

### `tools/make_figures.py`

- Skript `runs.csv` və hər GPT run-ının `logs/<run_id>.csv` faylını oxuyur; training və ya modelə toxunmur.
- `figures/validation_loss_curves.png` bütün səkkiz GPT run-ının validation əyrilərini göstərir. Bigram üçün yalnız bir qiymət olduğuna görə onu dashed üfüqi xətt kimi göstərir, training əyrisi kimi təqdim etmir.
- `figures/size_vs_validation_loss.png` yalnız S, M, L modellərini parametr sayına qarşı müqayisə edir; parametr oxu log miqyasındadır.

### `tools/make_samples.py` və `samples.txt`

- Skript L konfiqurasiyasını, `tokenizer.json`-ı və `ckpt/L.pt` best-checkpoint-ini yükləyir.
- Prompt yalnız bir newline tokenidir. Skript bunun həqiqətən bir ID olduğunu yoxlayır; sonra hər seed üçün temperature 0.8, KV cache və 120 yeni token ilə nümunə yaradır.
- Nümunələr seed 1, 2, 3 üçün `samples.txt`-dədir. R4-də qeyd olunan `shortlers`, `arriage`, `breckle`, `crove`, `acceeming`, `repliction` sözləri həmin fayldakı real çıxışlardır.

### `tools/build_report.py`, `tools/report_text.md` və `tools/facts.json`

- `report_text.md` hesabatın mətnini saxlayır. Dinamik nəticə yerləri `runs.csv`, training logları, config-lər, tokenizer, giriş mətni, speedup logu, BUGLOG və git tarixçəsindən proqramla doldurulur.
- Builder əvvəlcə hər run ID, config, log başlığı, loss, parametr sayı və speedup sətrini yoxlayır. Parametr düsturu fərqli nəticə versə, build dayanır. A3 üçün sonlu loss-ları saxlayır; onu nəticə cədvəlindən çıxarmır.
- `facts.json` əsas rəqəmləri, L/A3/M ən yaxşı log addımlarını, validation bytes/token-i, ilk merge-lərin byte repr-ini, speedup cihazını və git hash-lərini saxlayır. Beləliklə hesabat rəqəmləri sonradan mənbəyə qədər izlənə bilir.
- PDF builder adı ilk mətn sətri kimi yoxlayır, appendix səhifəsini tapıb əsas mətnin dörd səhifədən çox olmadığını təsdiqləyir. Specification notes ayrıca appendix-dədir.

## A1-A5 nəticələrini şifahi izah etmək

Bu cədvəldə fərq M validation loss-dan hesablanıb; bütün rəqəmlər `runs.csv`-dəki best validation loss-dur.

- **A1 - mövqe embedding-i yoxdur:** 3.9222, M-dən +0.1671. Model ardıcıllıqdakı mövqeyi ayrıca öyrənmir; yaxın tokenlərdən yaranan qaydanı ayırmaq çətinləşə bilər.
- **A2 - Post-LN:** 3.8090, M-dən +0.0540. Bu run-da Pre-LN daha aşağı loss verdi. Fərq tək seed və eyni təlim protokolu ilə müşahidə olunub; ümumi qayda kimi təqdim etmirəm.
- **A3 - max learning rate 0.01:** 3.7548, M-dən 0.0003 aşağı; logdakı loss-lar sonludur. On qat yüksək rate-in burada divergence yaratmaması maraqlıdır, amma validation üzrə ayrıca tuning etməmişəm və bir seed üstünlüyü sübut etmir.
- **A4 - dropout 0:** 3.7817, M-dən +0.0267. M-dəki dropout-un bu split və seed üçün bir qədər regularization verməsi ilə uyğun gəlir; bu yalnız mümkün izahdır.
- **A5 - block size 64:** 3.8078, M-dən +0.0528. Qısa context hər pəncərədə daha az əvvəlki mətn göstərir; bu, daha zəif nəticəyə mümkün səbəbdir. Eyni zamanda run-ın parametr sayı və token throughput-u da fərqlidir.

Əsas müdafiə qaydası: bu nəticələr tək seed ilə aparılan faktiki müqayisələrdir. Loss fərqlərini göstərə bilərəm, amma seed-lər təkrarlanmadan bu dəyişiklikləri ümumiləşdirilmiş səbəb-nəticə kimi deməməliyəm.

## Day 5 hand-off faylları

### `tools/package.py`

- Paketləmədən əvvəl run-ları, config və log uyğunluğunu, hesabatı, import səssizliyini və source scan-i yoxlayır.
- Git ağacı təmiz olmalı, tarixçədə ən azı 10 commit və 5 fərqli real tarix olmalıdır. Qısa tarixçəyə açıq razılıq bayrağı verilərsə, script çatışmazlığı səsli qeyd edir və `git_log.txt`-ə real git çıxışını qoyur.
- Zip-ə yalnız tapşırıqda göstərilən submission fayllarını və qovluqlarını əlavə edir; data, checkpoint və tooling arxivə düşmür.

### `tools/make_email_text.py`

- Ən yaxşı GPT və bigram loss rəqəmlərini `runs.csv`-dən oxuyur, e-mail gövdəsini və URL-encoded Gmail compose linkini qurur.
- Mətnin `FINAL_STEPS.md` daxilindəki versiyası ilə eyni olduğunu yoxlayıb parent qovluqda plain-text fayl yaradır. Yalnız fayl və link hazırlayır; heç bir mesaj göndərmir.

### `ai_disclosure.md`, `FINAL_STEPS.md` və `DEFINITION_OF_DONE.md`

- Disclosure hər A-F hissəsi üçün Codex-in kod yaratma rolunu və mənim özüm etdiyim, söhbət tarixçəsi ilə əsaslandırıla bilən işi ayırır. Burada kodu özüm yazdığımı və ya yoxladığımı iddia etmirəm.
- Son addımlar faylı hesabatı və disclosure-u oxumağı, oral müdafiə bələdçisinə baxmağı və e-maili özüm göndərib zip-i əlavə etməyi xatırladır.
- Done hesabatı tapşırığın checkbox-larını nəticə və yoxlama ilə qeyd edir; yalnız faktiki tamamlanan maddələr işarələnir.
