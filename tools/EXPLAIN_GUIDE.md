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
