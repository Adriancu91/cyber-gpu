# C-210, nota centrului 24 dec 18:01 — pentru sesiunea OS (doar propuneri; Cyber-GPU nu scrie în `cyber-universe`)

Explicațiile întregi: `docs/C-210_NOTA1801_CERERE.md` din `cyber-gpu`. Locurile de mai jos sunt CITITE pe OS `main` @ `8b2923cc`
(numerele de rând sunt de acolo). **Nimic de aici nu e compilat sau rulat în OS** (NETESTAT în QEMU): e lista exactă a schimbărilor,
după modelul cuvântului `--mareste-16` (P6-601), care trece deja prin toate locurile.

## 1. Trei cuvinte noi, la sfârșitul rândului (după tot ce e azi, inclusiv `--mareste-16`), în ordinea:
`[--nefinit-unde] [--scara-513 <S>] [--opreste-dupa-pas <N>]` — toate oprite implicit; fără ele, rândul e cel de azi, la bit.
Locurile (ca `--mareste-16` / `TRAIN_513_GROW16`): `ciclu.rs` r. 298 (`board_command_form`, scoase primele, de la coadă), r. 1138
(sufixele textului I9), r. 1178 (`board_refusal_hint`, motivul refuzului), r. 2365 (constantele), r. 3070 (`board_test`, scoase primele),
r. 3999 (atomicele puse), r. 4809 (atomicele șterse); `gpu_tur.rs` r. 827 (atomicele: un `AtomicBool`, două `AtomicUsize` / `AtomicU32`).
Doar într-un rând cu `--pasi-513` și `--punct-513` (rândul nopții); altfel refuz cu motivul.

## 2. `--nefinit-unde` (biblioteca: `nvidia_ga104::nefinit::locate`, `bed4c46`)
- La ramura `if !norm.is_finite() || !loss.is_finite()` (`gpu_i14.rs` r. 20101), **înainte** de `return`: copiază `plan0.g` și
  `acc.acc` VRAM → RAM pe bucăți, exact ca citirea gradientului de la `--norme-grupuri` (r. 20116-20130: `copy(…)`, `ram_vram_bytes`),
  apoi `nefinit::locate(&a, &g, Some(&acc))`, `verdict(&a)` și `lines(8)` în raport, cu prefixul `nefinit-unde:`.
- **Important (CITIT, r. 19914 și r. 18445):** cu `--doua-locuri`, pasul următor e trimis înainte cât rulează pasul acesta, iar
  micro-lotul 0 al pasului următor **scrie `g` / `acc`**. La NaN, pasul următor ar rula deja pe greutăți NaN (`opt_step` le-a stricat,
  `PAZA-NAN.md` §0), deci citirea ar vedea **tot gradientul NaN** și `locate` ar spune „la cap” — greșit, fără niciun semn.
  De aceea: cu `--nefinit-unde`, condiția de la r. 19914 primește `&& !nefinit_on` (pasul următor nu se mai trimite înainte, ca la
  `--norme-grupuri`). Aceleași lansări în aceeași ordine → **aceiași biți**; doar mai încet (de măsurat; DEDUS: câteva ms pe pas).
  Raportul: `nefinit-unde: pasul urmator netrimis inainte (citirea lui g / acc cu nimic in zbor)`.

## 3. `--scara-513 <S>` (biblioteca: `nefinit::probe_scale`, `nefinit::check_scale_pair`, sesiunea 499)
- `gpu_i14.rs` r. 16034: `let scale = match S din atomic { 0 => ts::LOSS_SCALE_513, s => nefinit::probe_scale(s as f32)? };`
  Aceeași variabilă `scale` merge azi la toate listele (r. 17449, 17541, 18736-18738) și la toate cuvintele 1/(S·n) (r. 18310, 18339,
  18356), iar norma se împarte la ea (r. 20068): nimic altceva de schimbat la calcul.
- Înaintea primei trimiteri: `nefinit::check_scale_pair(&acc, &plan_ultimul, &lista_ultimului_micro_lot, &uploads, scale)?` și
  `ScalePair::line()` în raport (§1b din `PAZA-NAN.md`: pragul tăierii și 1/(S·n) din aceeași S; altfel refuz, nimic trimis).
  `check_clip` de la r. 18751 rămâne (verifică deja pragul cu `scale`).
- **Semnătura punctului** (`ckpt_513_signature`, r. 22290) **nu** conține S: o rulare la altă S nu are voie să scrie punct (de aceea
  `--scara-513` cere `--opreste-dupa-pas`, §4). La o noapte P5 adevărată (după „da”-ul lui Kronos), S intră în semnătură — altă sarcină.

## 4. `--opreste-dupa-pas <N>` (fără scriere)
- `last_step` (r. 18618) devine `min(…, N)`; **nicio scriere de punct de control și niciun model final**: `ckpt_at` (r. 18441) întoarce
  `false` când cuvântul e pus (citirea punctului la pornire rămâne: reluarea din 88.000 se face ca azi). La fel la NaN (azi nu scrie oricum).
- Raportul, la capăt: `oprit dupa pasul N (--opreste-dupa-pas, C-210 18:01): niciun punct scris, punctul de pe disc neatins (pasul P)`.
- N trebuie să fie > pasul punctului de pe disc și < următorul pas de punct (aici 88.000 < N < 92.000), altfel refuz înainte de primul
  pas (`punctul de pe disc e la pasul P; --opreste-dupa-pas N trebuie intre P+1 si P+M-1`).

## 5. Testele propuse (QEMU, în `self_test`, fără placă)
- Rândul nopții + cele trei cuvinte trece `board_command`; în altă ordine sau fără `--punct-513` = refuz cu motivul.
- `--scara-513 12000` / `512` / `32768` = refuz (`probe_scale`); `8192` = acceptat; fără cuvânt: textul I9 la octet ca azi.
- `--opreste-dupa-pas` pe rularea simulată cu punct (`ckpt_cut`): fișierul punctului are aceeași sumă SHA-256 înainte și după.
