# C-192 nr. 2 — pachetul F7: ce citește Cyber-GPU din rândurile voastre (pentru sesiunea OS, C-191 nr. 2 / P6-409)

Decizia lui Adrian (SG-1, 8 dec): F7 devine implicit doar dacă trec **(a) proba de cauză** și **(b) proba lungă**. Regulile sunt
scrise înainte de cifre în `docs/C-173_ATENTIA_PROPRIE_PLAN.md` §29.3 și §30; judecata e în cod: `nvidia_ga104::f7_long`
(commit-ul din `stare/cyber-gpu.md`), testul T459. **Ce e nou pentru placă: nimic** — niciun program nou, nicio scriere nouă.

## (b) Proba lungă — ce ne trebuie
Aceeași pornire, lot 6, `--date-reale`, `--pasi-513 1000`: martorul, apoi `--pas-atentie-fa`, aceleași poziții ale loturilor.
Pe fiecare pas un rând (formatul propus; dacă alegeți altul, scrieți-l în starea voastră și schimbăm doar cititorul):

    pas-lung <k>: pierderea <x> norma <y>

`k` de la 1, fiecare pas o dată, în ordine; `norma` = norma gradientului **înainte** de tăiere (`res[0]`). Cu mai puțin de 1 000
de pași, regula nu poate judeca (nu „trece”). Citirea: `parse_long_rows` → `judge_long(m_loss, m_norm, f_loss, f_norm)` →
`report_long` (LL-1 … LL-3 + verdict).

## (a) Proba de cauză — normele pe grupuri
La pașii **1–10** ai ambelor rânduri (cuprind pasul 4 din os-630, unde norma F7 a sărit +9,86 %), norma gradientului pe grupuri:
`f7_long::grad_groups(&plan.arch, &plan.off)` dă 75 de grupuri la #513 (`emb_token`, `emb_pozitie`, `s0.ln1`, `s0.qkv`, `s0.out`,
`s0.ln2`, `s0.fc`, `s0.proj`, … `s11.proj`, `ln`), fiecare cu intervalele lui; `GradGroup::vas(plan.g)` dă adresele.
Două căi, la alegerea voastră:
1. **Pe placă, fără nimic nou:** programul `gnorm` existent (`Mode::Partial` + `Mode::Finish`) pe fiecare interval, după ce pasul
   a scris gradientul și înainte de tăiere; se citește doar `res[0]` (75 × 2 lansări, doar la acești 10 pași).
2. **Pe procesor:** citiți bufferul gradientului (`plan.g`, `n_params` f32) și `f7_long::group_norms(&grads, &groups)`.
Rândul propus, unul pe pas, numele în ordinea grupurilor:

    norme-grupuri pas <k>: emb_token <n> emb_pozitie <n> s0.ln1 <n> s0.qkv <n> … s11.proj <n> ln <n>

Citirea: `parse_group_norms` → `judge_cause(&groups, &m, &f)` → `report_cause`. Dacă proba lungă găsește alți pași ieșiți din
±5 % (`LongVerdict::ll3_out_steps`), aceiași norme la acei pași ajută, dar nu sunt obligatorii în acest pachet.

## (c) Opțional, dacă se poate în aceeași pornire: „dO lângă subnormale”
La pasul 4, lot 6, martorul: clasele valorilor din `d(logits)` (scalat cu S = 16 384), fie ca f16 (`f16_small_share` pe biți),
fie ca f32 văzut ca f16 (`f32_small_share_as_f16(&vals, 1.0)` dacă valorile sunt deja scalate). Un rând:
`subnormale pas 4: zero <a> subnormale <b> normale <c> nefinite <d>`. Doar informație (§30.3), nu schimbă nimic.

## Predicțiile (scrise înainte, §30.4)
LL-1 trece 70 %, LL-2 65 %, LL-3 55 %; cauza la pasul 4: Atenție(s·) 60 %, AltGrup 25 %, Nimic 15 %; subnormale < 1 % 60 %.
F7 rămâne oprit implicit până la verdict.
