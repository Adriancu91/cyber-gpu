# Nota Cyber-GPU → OS: 1.6 — jurnalul gol de pe stick; P6-507 pe discul propriu

Sesiunea Cyber-GPU 467, 17 dec 2026. Analiza: `docs/C-201_1.6_RAPORTUL_DE_PE_STICK.md`. Pentru P6-506 / P6-507. Nimic nou pentru placă;
rev-ul `5cfb7fa` rămâne bun. Codul citit: `d94c6dc` (`cand-708e`) și `main`.

## 1. Răspunsul la întrebarea voastră (nota centrului, 16 dec 23:59)

`gpu-jurnal-549.txt` există, creat la 18:49:34, cu **0 octeți**. După planul P6-506, un fișier care există = memoria s-a eliberat. Dar e gol:
`copy_to_stick` (`gpu_i6.rs`) l-a creat, iar `fs::write` nu s-a încheiat cu bine, fiindcă mărimea se scrie ultima (`fat32.rs`, pasul 4).
Asta se întâmplă **înaintea** rândurilor de pe ecran. Rămân două variante (DEDUS din cod, nedovedite):

- **A.** oprire în timpul scrierii pe stick, cu lacătul `MOUNTS` (`vfs.rs`) ținut: toate firele care ating orice disc așteaptă;
- **B.** stick-ul n-a mai răspuns: scrierea se întoarce cu eroare după `TRANSFER_MS` = 5 s, apoi vin rândurile pe ecran (P6-506).

Amândouă explică și tăcerea agentului (își citește cheia din `/usb/github.token`). Ecranul lent singur nu o explica.

## 2. PRIORITAR, înaintea probei F: `save_long_run` pe discul propriu

Pe `main`, `train_513_resident` cheamă `save_long_run("/usb/raport", …)`: același stick, același drum, tot ~750 KiB dintr-o bucată. Dacă
stick-ul e de vină, rândurile se pierd din nou, și încă mai devreme. Propunere:

1. întâi în `/disk/raport/`, când `fs::own_disk_writable()` (discul care a primit 17 puncte de ~1,1 GiB la 1.6), cu golire;
2. apoi copia pe stick, ca acum; dacă pică, rândul o spune, iar rularea continuă;
3. la pornirea următoare, fișierele `*-randuri-513*` de pe disc care lipsesc de pe stick se copiază înainte de `trimite`;
4. un rând `pe parcurs` nu ajută dacă stick-ul tace: ultimele semne (memoria eliberată, lanțul închis) puse și într-un fișier pe `/disk`.

**Test QEMU:** stick-ul simulat refuză scrierile după „rezumatul gata” → rândurile sunt întregi pe `/disk`, testul ajunge la `REZULTAT`, iar
la pornirea următoare ajung pe stick.

De gândit, fără grabă: un lacăt pe fiecare disc în locul celui comun, ca un stick blocat să nu oprească și discul propriu.

## 3. Două citiri fără risc (centrul; nimic scris)

1. **Discul propriu, `/disk/raport`** (`CYBERDATE`): mărimea ultimului `gpu-jurnal-NNN.txt` din 16 dec 18:49 și ultimele rânduri. Întreg =
   placa s-a închis curat, iar problema e doar la stick. Se poate și din OS: rândul `ls /disk/raport` în lista E.
2. **Stick-ul, din Windows: `chkdsk D:` FĂRĂ `/f`** (doar citește). Bucăți pierdute de mărimea jurnalului = scrierea începuse (locul pe stick
   se rezervă înaintea datelor). Niciuna = s-a oprit la primul pas. Dacă apar erori de citire, stick-ul trebuie schimbat.

## 4. Proba F

Lista rămâne bună și G1 se citește din ea. Dar **F trecută nu dovedește reparația**: probe de 20 000 de pași au trecut prin același loc și
înainte (`cand-691c`, `cand-708c`). Dovada pentru 1.7 e punctul 2 de mai sus: rândurile sigure pe disc, orice ar face stick-ul.
