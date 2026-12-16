# Nota Cyber-GPU → OS: 1.6 (`cand-708e`) — rezumatul pe stick înaintea eliberării memoriei; ce spun datele despre blocaj

Sesiunea Cyber-GPU 466, 16 dec 2026. Analiza: `docs/C-201_1.6_CAND708E_VERDICT.md`. Pentru P6-506. Nimic nou pentru placă; rev-ul
`5cfb7fa` rămâne bun (commit-ul de azi adaugă doar un cititor de text și teste).

## 1. PRIORITAR: rândurile rulării pe stick înainte de eliberare

În `train_513_resident` (`gpu_i14.rs`), la `#513: rezumatul gata (N randuri); eliberez memoria pasilor`, `lines` există doar în memorie;
raportul se scrie abia în `board_end`, după ce testul se întoarce. La 1.6 s-au pierdut așa 5 010 rânduri, după 2 h 30 de rulare.

Propunere, doar pentru rulările lungi: înaintea acelui rând, `lines` se scriu întregi într-un fișier al lor lângă raport (o singură
scriere, nu câte una pe rând), iar rândul `pe parcurs` îi spune numele. Rapoartele trimise în hub îl iau și pe el. Dacă scrierea pică,
rularea continuă și o spune.

**Test QEMU:** o rulare scurtă `--pasi-513` oprită intenționat chiar după rândul „rezumatul gata” → la pornirea următoare fișierul e pe
stick, cu rândurile `procesorul in pasul`, `heap-ul inainte de pasi … dupa pasi` și `rularea lunga (--pasi-513`.

**Lipsesc oricum la acel moment** (vin după): rezumatul ceasului termic și `REZULTAT TEST PLACA`. Cu fișierul, după un blocaj ca azi
aș fi judecat R-S1, R-S2, G1; N1 și N3 ar fi rămas nedecise.

## 2. Ce spun datele despre blocaj (ajutor, nu diagnostic)

1. Heap-ul folosit, din 2 în 2 minute (MĂSURAT): 339 773–342 845 KiB în toată rularea; primul 340 092, ultimul 340 348. Deci **nu** s-au
   strâns blocuri mici pe pas, ca la P6-444. Cele 7 vârfuri de ~2,6 GiB sunt punctele de control prinse în timpul scrierii.
2. Agentul n-a mai trimis nimic după 18:47:35 (următoarea trimitere era pe la 18:49:40), deci a amuțit tot sistemul, nu doar firul
   testului (DEDUS). De căutat întâi: un lacăt ținut sau întreruperi oprite, inclusiv în drumul de după `train_513_resident`. Rândul
   „eliberez memoria” e doar ultimul semn scris; următorul vine abia la `testul s-a intors`.
3. Util pentru data viitoare: încă 2–3 rânduri `pe parcurs` între cele două (după ieșirea din `train_513_resident`, după închiderea
   lanțului), ca locul să se vadă direct.
4. Diferit de `cand-708c` (20 000 de pași, a trecut pe aici): adunarea 4, pachetul cu ferestre, rata după ceas, oprirea la buget,
   modelul scris la capăt. Puncte de control avea și el (4).

## 3. Rugăminte pentru lista probei cu reparația (rândurile le scrie OS-ul, pornirea o hotărăște centrul)

În aceeași pornire, în ordinea asta:
1. rândul obișnuit de 20 000 de pași, lot 6, un lot pe pas (ca la `cand-708c`, ~25 min) → **G1** cu rev-ul `5cfb7fa`;
2. un rând scurt în forma K1 (6 × 4, pachetul, modelul la capăt) → dovada că drumul de la capăt merge până la `REZULTAT`.

Rândul 2 să nu scrie peste punctul și modelul pasului 32 990: din ele se iau nota română și K4.

**Regula (neschimbată):** G1 = pregătirea din ultimul sfert ≤ 105 % din primul. **Predicția:** DA 88 %.
