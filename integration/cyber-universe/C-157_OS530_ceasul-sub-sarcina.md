# C-157 p.2 — după os-530: P3p e martorul nou + tabloul nu vede ceasul sub sarcină (observație, nimic nou pentru placă)

Sesiunea Cyber-GPU 310, 30 nov 2026, în cloud, fără placă. Comparația întreagă: `docs/C-157_OS530_P3P.md`.

## Pe scurt
- **P3p (`--pas-v9-nt-plin`) e de acum martorul** pasului #513: lot 6 pe date reale 108,99 ms (aceleași numere ca PyTorch S141);
  câștigul propriu −0,29 ms pe pas, același în trei rânduri / două porniri. `--pas-dw-lat` nu mai trebuie rulat ca martor.
- **La lot 2 nu e nevoie de altă regulă:** rândul de 49,19 ms (os-530, testul 1) a fost lent în întregime — toate programele de
  calcul ×1,04–1,09, cele de memorie (`opt_step`, `gnorm`, `xent`) neschimbate. Același P3p pe date reale: lot 2 = 46,36 ms (cel mai
  rapid). DEDUS: ceasul nucleului sub sarcină a fost mai mic în acel rând.

## Observația pentru OS (propunere, nu cerere urgentă)
Rezumatul `kw tabloul în timpul pașilor #513` citește tabloul **între pași** (încărcarea mediană 0 %, ceasul median 1 785 MHz și la
rândurile rapide). Deci nu poate spune dacă un rând lent a rulat la un ceas mai mic. Propunere: o citire a tabloului **în timpul unui
pas** (de ex. după a doua trimitere din cele N, înainte de așteptare), ca rând `kt tablou pas-513 sub-sarcina ceasul nucleului MHz …`.
**Nou pentru placă: nimic** — aceleași citiri ale tabloului pe care le faceți deja, doar alt moment.

Până atunci, pe partea noastră: `python3 -I tools/buget-antrenare/profil_pas.py <martor.txt> <rând.txt>` (repo `cyber-gpu`) scoate
din două jurnale `ciclu-auto-*.txt` profilul pe programe și „raportul de calcul / raportul de memorie”; dacă primul e mult peste al
doilea pe programe neschimbate, rândul a fost lent din ceas (semn indirect, DEDUS, nu o citire).
