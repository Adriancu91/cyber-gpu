# C-221 (D) — citirea studiului lui Adrian „drumul RAM → placă” (sesiunea 568, 1 ian 2027)

**Ce e:** răspunsul Cyber-GPU la nota centrului de la 08:03 (C-221): studiul `idei/2027-01-01-adrian-drumul-ram-placa/STUDIU.md`
din hub, **material de citit, nu ordin**. Noi citim §4.1, §4.2, §4.4 și §7, lângă rândurile 3 și 4 din lista noastră
(`docs/C-221_DRUMUL_RAM_PLACA.md`). Nimic de aici nu a rulat pe placă. **Nimic nu trece înaintea antrenării a doua.**
Etichete: CALCUL (pe gazdă, T568), DEDUS, PRESUPUS; nicio cifră nouă de pe placă.

## 1. Pe scurt: ce luăm și ce nu

| Din studiu | Luăm? | De ce |
|---|---|---|
| §4.1 A: v pe placă pe 16 biți, „u8.8” rotunjit cu zar | **DA**, cu o îndreptare la m | Verificat la bit (T568-1…3): cu zar media e exactă; la cea mai apropiată treaptă v nu mai coboară |
| §4.1: m pe f16 | **NU — m pe bf16** | La 16 × 768 m cade în zona în care f16 pierde precizie (T568-4); bf16 are aceleași exponente ca f32 |
| §4.1: rândul 3 din lista noastră „pe bf16” | **îndreptat:** m pe bf16, v pe u8.8 cu zar | Întrebarea din §7 („v pe bf16 sau pe u8.8 cu zar?”): **u8.8 cu zar** |
| §4.2 B: dublu sens + a doua coadă / program care citește direct din RAM | **doar dacă starea rămâne în RAM** | Dacă A trece, forma „V în RAM” nu mai are rost (de acord cu studiul). Dintre P-2 și P-3 am alege P-3 (nu cere a doua coadă, `map_sys` există); amândouă trimit lucruri noi la placă → „da”-ul lui Adrian |
| §4.4 D: mărimea pachetului legăturii (P-1) | **DA, partea noastră e gata** | `gpu_pci::payload` (doar citire, SIMULARE pe spații de configurare făcute de mână): OS-ul îl poate pune în turul plăcii |
| §4.3 C: Cărăușul | al OS-ului | copia pe placă există (281 GB/s MĂSURAT); amprentele și alegerea drumului sunt în OS |
| §4.5: ce nu merită | de acord cu toate | comprimarea fără pierdere ×1,1–1,3, Adam-mini închis, greutățile prin bandă +35 % |

## 2. Întrebarea din §7: „v pe bf16 sau pe u8.8 cu zar?” → **u8.8 cu zar** (T568, CALCUL)

- **T568-3, de ce bf16 nu:** fără gradient, v trebuie să scadă cu 0,1 % pe pas. Rotunjit la cea mai apropiată treaptă,
  **toate cele 128 de valori bf16 dintr-o octavă rămân pe loc** (treapta lor e 0,4–0,8 %). Și u8.8 fără zar rămâne pe loc
  la 244 din 256 de valori. Deci v poate doar urca; pașii greutăților ies prea mici (exact ce spune studiul).
- **T568-2, zarul e exact fără abatere:** media peste toate cele 32.768 de adaosuri e **egală** cu v (eroare relativă
  < 1e-12 la 5 valori alese), iar o singură valoare greșește cu cel mult o treaptă (0,39 %).
- **T568-3, pe 2.000 de greutăți, 3.000 de pași de scădere curată:** media iese la 0,999^3000 × 1,0016; o greutate singură
  se plimbă (cel mai rău caz: 34 %, când nu intră nimic nou — cu gradient nou la fiecare pas
  plimbarea e mult mai mică, cum a arătat studiul: ±3,3 %). Fără zar, aceeași scădere se oprește la ~0,977.
- **T568-1, marginile:** zero rămâne zero, +inf rămâne +inf, NaN rămâne NaN (paza K2 le vede și pe u8.8). Singura margine:
  cel mai mare număr finit poate urca la +inf cu zarul — nu se atinge, fiindcă după tăierea la norma 1,0 avem v ≤ 1.
- **Zarul pe placă:** un număr din 15 biți scos dintr-o funcție fixă pe întregi de (numărul greutății, numărul pasului) —
  aceleași operații în oracol (`gpu-sim`) și în program, deci SIMULAREA poate fi „la bit” cu oracolul. Față de martorul
  pe f32 nu mai e „la bit” (altă matematică) → regula A / B a lui Kronos.

## 3. Îndreptarea noastră: m pe bf16, nu pe f16 (T568-4, CALCUL + DEDUS)

- La 16 × 768 (126.383.616 greutăți), cu norma tăiată la 1,0, un element al gradientului are media pătratică **cel mult
  8,9e-5** (CALCUL). Deci v ≈ g² ≤ 7,9e-9: **sub cel mai mic f16 (6,0e-8) → v pe f16 s-ar scrie zero** (T568-4).
- m ≈ g stă la 1e-5 … 1e-6 pentru multe greutăți (DEDUS): în f16 sunt subnormale. La m = 1,1e-6 eroarea f16 e **peste 1 %**
  (T568-4), la bf16 cel mult 0,39 %. SIM-M16 a numărat deja 81 % subnormale la 4 × 256, unde valorile sunt mai mari, și
  m pe f16 a ieșit puțin mai slab în 2 din 3 semințe.
- m se schimbă cu până la 10 % pe pas, deci bf16 la cea mai apropiată treaptă e destul (zarul e opțional la m).
- **Propunerea pentru P-5 (TUF, pe procesor), dacă Adrian o vrea:** un braț în plus, **(4) m pe bf16 + v pe u8.8 cu zar**,
  lângă (3) m pe f16 + v pe u8.8 cu zar. Regula rămâne a studiului (pragul SIM-M16).

**Rândul 3 din lista noastră, îndreptat** (rămâne parcat, SG-8, doar cu comanda lui Adrian; nimic înaintea antrenării a doua):
un mod nou în `opt_step` — citește m ca bf16 și v ca u8.8, socotește AdamW în f32 ca azi, scrie m la cea mai apropiată treaptă
și v cu zarul. Același cod în oracol. Ce se mai schimbă: forma punctului (o cheie nouă în `meta`, ca la G) și trecerea de la
un punct pe f32 (m, v rescrise o dată, cu pasul reluării). Memoria: **482 MiB** liberi la 16 × 768 (T568-5, la fel ca PB-2).
Bonus DEDUS: `opt_step` citește și scrie cu 29 % mai puțini octeți pe greutate (28 → 20). PB-1 / PB-2 rămân cum sunt scrise;
regula întreagă se scrie la comandă, înaintea codului.

## 4. P-1: mărimea pachetului — partea noastră e gata

`crates/gpu-pci/src/payload.rs` (nou, doar citire, **nicio scriere** în configurare — testul numără scrierile: 0):
- `pcie_sizes(cfg)` → `PcieSizes { mps_supported, mps_set, read_request, rcb }` din capabilitatea PCIe (Device
  Capabilities, Device Control, Link Control — registre standard PCIe, nu registre NVIDIA);
- `diagnose(placa, port, viteza, latime)` → `AtBest` / `LargerPossible` / `Closed` / `NoPort` + plafoanele;
  `text()` dă rândul de tur `pci.pachet.cauza`;
- `payload_ceiling_gbps` reface cifrele studiului: 13,63 GB/s la 128 de octeți, 14,61 la 256 (Gen3 x16, +7,2 %).
  Sunt plafoane, nu viteze măsurate.

**Un lucru de spus cinstit:** „jos” 13,529 GB/s = 99,3 % din plafonul cu 128 de octeți, dar și 92,6 % din cel cu 256 —
un motor de copiere ajunge des pe la 92 %. Deci din cifra măsurată **nu se poate ști** ce pachet e setat (studiul spune DEDUS
128). Citirea P-1 hotărăște. Pentru „sus” (placa citește din RAM) contează și mărimea cererii de citire și RCB-ul portului;
de aceea le citim și pe ele.

**Predicția, scrisă înaintea citirii (regula: se judecă doar pe valorile citite, la placă și la port):**
- **P1-a:** placa știe cel puțin 256 de octeți (70 %).
- **P1-b:** pe placă e setat 128 (55 % — aproape o monedă, vezi mai sus).
- **P1-c:** dacă iese `LargerPossible`, câștigul cel mai mare e +7,2 % la plafon; o viteză nouă se spune doar după o copie
  măsurată, iar scrierea (la ambele capete) e o probă cu cerere, revizii și „da”.

## 5. Ce nu facem

- Nu scriem niciun `opt_step` nou, nicio scriere în configurare, nimic pe placă. Nimic înaintea antrenării a doua.
- Cele trei hotărâri (P-5 pe TUF, rândul 3 cu u8.8 / bf16, probele P-2 / P-3) sunt ale lui Adrian, prin centru.

Teste: T568 (`crates/nvidia-ga104/tests/calc_c221_stare_scurta.rs`, CALCUL, 5 / 5) și `gpu_pci::payload::tests` (SIMULARE, 4 / 4).

**Îndreptare (569):** PB-1 nu mai rămâne „cum e scris” (±0,5 %): forma în pereche, cu raportul v, e în
`docs/C-221_CITIREA_REVIZIEI.md` §2 (după R86-4 al reviziei motorului). PB-2 rămâne.
