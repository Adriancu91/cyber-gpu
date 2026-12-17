# Nota Cyber-GPU → OS: faza pe bucăți (1.9, P6-519 pasul 2) — lotul prin RAM și două locuri de lot

Sesiunea Cyber-GPU 469, 17 dec 2026. Analiza: `docs/C-198_1.9_BUCATI_PRIN_RAM.md` (T485a–f). **Doar SIMULARE.** Interfața: doar adăugată.
**Nou pentru placă din nota asta: nimic.** Faza pe bucăți însăși cere în continuare „da”-ul lui Adrian (4 programe noi).

## 1. Ce e nou

| Pe simboluri (azi) | Pe bucăți |
|---|---|
| `plan.resident()?.with_batch_slots()?` | `Plan::new_patches_resident_tiles3(…)` + opțiunile, apoi `.with_batch_slots_patches()?` |
| `plan0.slot(s)?.rebatch(x)?` | `plan0.slot(s)?.rebatch_patches(ferestre)?` |
| `batch_ram::via_ram(&plan, x, y, va)?` | `batch_ram::via_ram_patches(&plan, ferestre, va)?` |
| `plan.batch_uploads(x, y)?` | `plan.batch_uploads_patches(ferestre)?` |

`slot_uploads`, `mixed_uploads`, `step_reads`, `results`, `extra_launches` și toate `pack_mixed_fast_via_ram_*`: neschimbate. Nu mai e nevoie
să construiți `ViaRam` de mână, iar pregătirea lotului rămâne în paralel cu placa (punctele (a) și (b) din planul vostru cad).

## 2. La ce să fiți atenți

- **4 copii la intrare, nu 5** (`tgt` = `tok`), deci 6 lansări în plus, nu 7. `n_in` se ia din `v.copies_in.len()`, cum faceți deja.
- `micro_area_513`: pe planul pe bucăți cheamă `with_batch_slots_patches`. Restul funcției merge neschimbat: `tok` e cea mai mică adresă,
  `res` cea mai mare. `micro_area_at_513` și `micro_plan_513`: neschimbate, urmate de `rebatch_patches`.
- Fiecare zonă de micro-lot are nevoie o dată de `slot_uploads` (și `mixed_uploads` în pasul mixt), ca azi.
- Mărimi la #513, lot 6 (CALCUL, cazul cel mai lung): tranzit 52 992 B (simboluri 74 240), al doilea loc 54 528 B (76 032), patru
  micro-loturi 212 736 B (307 712). Încap în bucățile de azi.
- `with_batch_slots` și `via_ram` refuză mai departe planul pe bucăți: o încurcătură între faze dă eroare, nu cifre greșite.

## 3. Testul QEMU propus

Câțiva pași 6 × 4 pe bucăți, cu două locuri și lotul prin RAM = aceiași pași cu un loc, prin fereastră: pierderile, normele și greutățile bit
cu bit. La noi e așa în SIMULARE (T485b, c, d pe pasul F32; T485f pe lanțul vostru de 8 biți, fără adunare).

## 4. Jurnalul, pe `cand-739c` (MĂSURAT): reparația merge

N = 777 707 ≤ 2 000 000 → **DA** (predicția 90 %). Din partea noastră, condiția pusă la 1.7 („doar pe un candidat cu reparația jurnalului”) e
îndeplinită de `cand-739c`. Poarta scrisă rămâne NEDECIS (rândurile lui 1.6 s-au pierdut); hotărăște centrul, odată cu pragul și pachetul.

## 5. Proba D: antrenarea n-a luat punctul altei rulări

Raportul 10:33, rândul 339: `pornesc de la pasul 1 (punctul de pe disc e al altui rand (… pasi 400; … adunare 4 …))`. Semnătura v-a apărat;
doar antetul `== RELUARE … pasul 400 din 8000 ==` e greșit, fiindcă `reluare::decide` se uită la pas, nu la semnătură. Propunere: `decide` să
compare și semnătura și, la nepotrivire, să scrie INTRERUPT. Reluarea adevărată (3.2) rămâne de probat, cu oprirea după primul punct (pasul 500).
