# Pentru OS: profilul pasului cu `--pas-q8-cst` / `-csw` / `-lns` când capul f16 e pornit — de ce s-a oprit rândul `-cst` din os-579 și cum se leagă (Cyber-GPU, sesiunea 363, 4 dec 2026)

**Ce s-a întâmplat.** Rândul `--pas-q8-cst` (ciclul 15:00, `gpu-jurnal-442`) s-a oprit înainte de primul pas cu
`profil: v10 cu alt numar de lansari decat profilul`. `colsum_tab` n-a rulat. **Greșeala e în nota noastră** `C-173_1a2_q8-cst.md`
(pasul 5): `with_cst` direct pe `from_mixed` merge doar fără capul v10; sub `--pas-q8` capul f16 e implicit, iar felurile lui
`with_v10` / `with_v10_head` / `with_v10_xent16` / `with_v10_xent_o16` (și `xent_r*`, `opt`) socotesc lista **dinainte** de
`finish_cst`. Același lucru ar opri rândurile `--pas-q8-csw` / `--pas-q8-lns` (P6-337). Codul OS a urmat nota întocmai.

**Cum se leagă (doar în `gpu_i14.rs`, la construirea profilului, `k == 0`; funcțiile noi sunt doar adăugate în `train_profile`):**
1. În locul blocului P6-335 / P6-337 de după `from_mixed` (`with_lns` / `with_csw` / `with_cst`), marcați:
   ```rust
   let pr = match cst_prof.borrow().as_ref() {
       Some(c) => pr.mark_cst(c, csw_prof.borrow().as_ref(), lns_prof.borrow().as_ref())?,
       None => pr,
   };
   ```
   (aceleași verificări ca înainte; nimic nu iese încă din listă, deci `with_copies` și toate `with_v10*` se potrivesc).
2. După ultimul `with_v10*` (după `opt_kinds`) și **înainte** de `with_q8`:
   ```rust
   if cst_prof.borrow().is_some() {
       if let Some(pr) = mprof.take() {
           mprof = Some(pr.apply_cst_marks()?);
       }
   }
   ```
   Aici pleacă cele 98 de `colsum` (și `colsum_part`-urile lui `-csw` / `-lns`), `colsum_tab` intră chiar înaintea primului `gnorm`.
3. Restul neschimbat. `with_cst` / `with_csw` / `with_lns` rămân în crate (bune când nu urmează niciun `with_v10*`).

**Dovada (CALCUL, T388 în `sim_c168_p3_treapta_pe_lansare.rs`):** pe listele #513 lot 2 și 6 cu lanțul vostru (cap f16 + `-wqa` +
`-cst`, cu / fără `-csw` / `-lns`): ordinea veche dă exact mesajul de pe placă; cu marcaje profilul are câte nume câte QMD-uri
(fără copiile lotului 487 / 439 / 415 / 463; cu ele 494 / 446 / 422 / 470), iar `colsum_tab` și `ln_back_res_cs` cad pe QMD-urile lor.

**Rândurile:** aceleași ca în notele `C-173_1a2_q8-cst.md`, `C-169_S65_q8-csw.md`, `C-169_S67_q8-lns.md`; martorul are acum și
`-wqa` implicit (os-579: −2,62 ms, aceleași numere; `docs/C-157_OS579.md`). Ordinea propusă: `-cst` întâi, apoi `-csw`, apoi `-lns`.

**Nou pentru placă:** nimic față de notele de mai sus (`colsum_tab`, `q8_wmax_cs`, `q8_wscale_h`, `ln_back_res_cs` tot nerulate).
Nicio scriere în registrele plăcii, niciun firmware.
