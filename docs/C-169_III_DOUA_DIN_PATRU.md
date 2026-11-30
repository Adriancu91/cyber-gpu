# C-169 III — „2 din 4 sărite” (`mma.sp`): sursele, ce cere instrucțiunea, drumul curat

Sesiunea 311, 30 noiembrie 2026, în cloud, FĂRĂ placă. **Doar document, fără cod** (cum cere C-169 punctul 5).
Aprobarea lui Adrian (29 nov 17:03, `DECIZII.md` din hub): se lucrează **doar pe un drum curat** — documentație publică +
comportament observat pe placa noastră; nimic copiat, nimic dezasamblat din programele altora, nimic GPL, nicio încălcare a EULA NVIDIA.

Etichete: **CITIT** = scris așa în sursa numită; **DEDUS** = socoteala noastră din cifre citite sau măsurate; **NECUNOSCUT** = nu știm.

## 0. Pe scurt (pentru Adrian)

1. Instrucțiunea există pentru placa noastră (familia Ampere, de la `sm_80`), pentru întregi pe 8 biți, formele 16×8×32 și 16×8×64
   (CITIT). Doar **operandul A** poate fi „rar”: din fiecare 4 numere consecutive pe K, 2 sunt zero și nu se mai trimit; în plus vin
   **metadatele** (unde stau cele 2 rămase) și un **selector** (care fire dau metadatele).
2. **Mesa NAK nu o poate scoate azi** (CITIT în sursa Mesa 26.3.1, cea pe care o folosim): instrucțiunea lui `imma` are doar 3 operanzi
   (A, B, C), niciun loc pentru metadate, și nici Vulkan / SPIR-V nu are o operație „rară” pe care NAK să o primească.
3. **Codificarea ei nu e publică.** Din cele 6 drumuri cercetate, singurul care rămâne curat pe regulile noastre e **D6: observarea pe
   placa noastră**, pornind de la codificarea `imma` pe care o avem deja (din NAK, MIT). Acesta e drumul ales.
4. **Dar nu-l pornim acum.** Câștigul socotit e mic: doar înmulțirile „înainte” sigur, iar la 8 biți plafonul e L2-ul, nu circuitele
   (confirmat indirect de os-531, venit în timpul sesiunii) → **~×1,14 pe o înmulțire, ~1–2 % pe pas**. Proba ar trimite plăcii
   cuvinte de instrucțiune nevăzute niciodată. **Propunerea noastră: piciorul III rămâne în sertar**; îl redeschidem doar dacă R1
   (Kronos: învață la fel cu greutățile „2 din 4”?) trece **și** citirile scad atât încât circuitele devin plafonul — și atunci tot
   cu un „da” separat al lui Adrian pentru proba pe placă.

## 1. Ce cere instrucțiunea (sursele publice)

Documentația NVIDIA (PTX ISA, secțiunea „Sparse Matrix Multiply-Accumulate”) n-am putut-o deschide în această sesiune: citirea paginii
`docs.nvidia.com` a fost refuzată (rulare programată, nimeni n-a putut aproba accesul). Am citit în schimb **descrierea instrucțiunii din
LLVM** — compilatorul deschis care scrie PTX (licența Apache-2.0 cu excepția LLVM), care o transcrie după PTX ISA ca să o poată genera și
testa. E o sursă de specificație, nu cod pe care îl folosim. Fișierele (ramura `main`, citite 30 nov 2026):
`llvm/include/llvm/IR/IntrinsicsNVVM.td` (clasele `NVVM_MMA_SP`, `NVVM_MMA_SP_SUPPORTED`, `WMMA_REGS` cu `IsSparse`) și
`llvm/test/CodeGen/NVPTX/wmma.py` (`get_mma_sp_ops`, `is_mma_sp_variant_supported`, `sp_selector_gen`).
**De confirmat cu PTX ISA** la prima sesiune care poate citi pagina (sau Adrian o deschide); nimic din cod nu depinde încă de ele.

| Ce | Valoarea | Stare |
|---|---|---|
| Forma scrisă | `mma.sp.sync.aligned.<formă>.row.col{.satfinite}.s32.<tipA>.<tipB>.s32 d, a, b, c, e, f;` și varianta `mma.sp::ordered_metadata…` | CITIT (LLVM) |
| Unde merge | `.sp` simplu de la PTX 7.1; `::ordered_metadata` de la PTX 8.5 și `sm_80` | CITIT (LLVM) |
| Forme pentru întregi pe 8 biți | `m16n8k32` și `m16n8k64`, A și B `.s8` / `.u8`, C și D `.s32`; `.satfinite` permis doar la întregi | CITIT (LLVM) |
| Alte forme (pentru context) | f16 / bf16: `m16n8k16`, `m16n8k32`; tf32: `m16n8k8`, `m16n8k16`; întregi pe 4 biți: `m16n8k64`, `m16n8k128`; e4m3 / e5m2: `m16n8k64` (plăci mai noi) | CITIT (LLVM) |
| Câte registre pe fir | `m16n8k32` .s8: **A = 2** cuvinte de 32 de biți (la dens 4 → A trimis pe jumătate), B = 2, C = D = 4; `m16n8k64` .s8: A = 4 (dens 8), B = 4, C = D = 4 | CITIT (LLVM) |
| Metadatele `e` | un registru de 32 de biți pe fir | CITIT (LLVM) |
| Selectorul `f` | o constantă: `m16n8k32` .s8 → **0 sau 1**; `m16n8k64` .s8 → **doar 0** (la f16 `m16n8k16` → 0…3). Spune care fire ale fiecărui grup de 4 dau metadatele | CITIT (LLVM) |
| Tiparul „rar” | 2 din 4 pe K la 8 și 16 biți (1 din 2 la tf32); A se ține **comprimat** (jumătate din K) | din plan (`idei/2026-11-29-centru-calcul-propriu.md`) și din numărul de registre de mai sus; așezarea exactă a celor 2 indici de 2 biți în `e` = **NECUNOSCUT** până la PTX ISA |
| Viteza pe GeForce Ampere | whitepaper-ul GA102, Anexa A: circuitele tensoriale dau **de 2 ori** operațiile cu „rar” (cifrele cu notă de subsol) | din sursa planului; pentru GA104 DEDUS (aceeași generație de SM) |

## 2. Poate Mesa NAK să o scoată? — **NU** (CITIT în Mesa 26.3.1)

Am citit sursa uneltei noastre (`archive.mesa3d.org/mesa-26.3.1.tar.xz`, SHA-256 `4e4e438e…48961` = cel din `tools/nak/build2.sh`),
dosarul `src/nouveau/compiler/nak/`:
- `ir.rs`: `OpImma` are `dst`, `mat_size`, `src_types`, `saturate` și **exact 3 surse** (A, B, C). Niciun câmp pentru metadate sau selector.
  Formele știute: `M8N8K16`, `M8N8K32`, `M16N8K16`, `M16N8K32`, `M16N8K64` (ultima doar pe 4 biți, densă).
- `sm70_encode.rs`: la codificarea lui `imma` se pun doar: codul `0x237`, destinația, cele 3 registre-sursă (biții 24–31, 32–39, 64–71),
  „B pe coloane” (bitul 74), forma (biții 75 și 85–86), semnul lui A și B (76, 78), saturarea (82). Nimic despre „rar”.
- `from_nir.rs`: `imma` se naște doar din `cmat_muladd` (înmulțirea „cooperative matrix” din Vulkan), cu 3 matrice.
- `src/compiler/nir/nir_intrinsics.py` și gramatica SPIR-V din Mesa: **nicio operație de matrice „rară”** (singurul „sparse” din SPIR-V e
  „SparseResidency”, pentru texturi — altceva). Deci NAK nici n-ar avea de unde primi cererea.
- Concluzie: ca NAK să scoată `mma.sp` ar trebui (1) o extensie Vulkan / SPIR-V nouă și (2) cineva din Mesa care o codifică. Nu știm să
  fie în lucru (NECUNOSCUT); nu ne bazăm pe ea.

## 3. Drumurile pentru codificare și care e curat

| # | Drumul | Curat pe regulile noastre? | Verdict |
|---|---|---|---|
| D1 | Așteptăm Mesa NAK (MIT) să o adauge | da | **nu există azi** (§2) |
| D2 | Codificarea din documentația publică NVIDIA | da | **nu există**: NVIDIA nu publică codificarea instrucțiunilor plăcii (doar PTX, limbajul de deasupra) |
| D3 | Tabelele altor asambloare deschise (de tip CuAssembler / TuringAs) | **nu**: tabelele lor sunt învățate din ieșirea dezasamblorului NVIDIA → am moșteni „dezasamblat”, interzis de `cyber-universe/docs/CLEAN_ROOM.md` | respins |
| D4 | Compilăm PTX-ul nostru cu `ptxas` (NVIDIA) pe workstation și citim ieșirea cu dezasamblorul NVIDIA, ca să aflăm biții | **nu** pe regula noastră („niciodată … dezasamblat”), iar ce permite EULA CUDA aici e o întrebare de jurist, nu a noastră | respins |
| D5 | `ptxas` ca unealtă pe gazdă (ca NAK), octeții folosiți așa cum ies, fără să-i citim | fără dezasamblare, dar: schimbă decizia din 26 oct (compilatorul = Mesa NAK), aduce termenii EULA CUDA într-un repo proprietar public și ne lasă cu un program pe care nu-l putem lista și verifica (verificările J1–J4 din I3 se fac pe listarea NAK) | **nu fără o decizie nouă a lui Adrian**; nu-l propunem |
| D6 | **Observarea pe placa noastră:** pornim de la cuvântul `imma` pe care îl scoate NAK (MIT, §2) și încercăm, pe placă, variante în câmpurile pe care NAK le lasă 0, cu un oracol pe procesor care spune ce trebuie să iasă dacă varianta e „rară” | da: doar semnificația din documentația publică (ce trebuie să calculeze `mma.sp`) + ce face placa noastră; nu se deschide, nu se copiază și nu se dezasamblează niciun program NVIDIA; nu se atinge firmware-ul | **ALES** (cu condițiile din §5) |

De ce D6 e curat (citirea noastră, nu suntem juriști): e exact definiția din aprobarea lui Adrian — „documentație publică + comportament
observat pe placa noastră”. Nu folosim nicio unealtă NVIDIA, deci EULA CUDA nu intră în joc; driverul NVIDIA nu e instalat în OS-ul nostru;
firmware-ul GSP rulează cum rulează azi, nu-l analizăm. Sursele noastre: PTX ISA (ce înseamnă instrucțiunea), LLVM (formele, citite ca
specificație), Mesa NAK (MIT: cuvântul `imma` de plecare), placa.

## 4. Cât ar câștiga (DEDUS, pe cifrele din I3)

Pentru o înmulțire `Y = X · Wᵀ`, A „rar” trebuie să fie **greutatea W** (activările X nu au tipar „2 din 4”). Așa se vede pe cele trei feluri:
- **înainte** (`Y = X·Wᵀ`, A = W, K = intrarea): merge, dacă greutățile sunt ținute „2 din 4” pe intrare;
- **dX** (`dX = dY·W`, A = Wᵀ, K = ieșirea): tiparul trebuie să fie „2 din 4” **și pe cealaltă axă** a lui W. Masca de la „înainte” nu-l
  dă. Ar trebui o mască „transpozabilă” (2 din 4 pe ambele axe deodată, mai strictă) — idee cunoscută în literatură (Hubara și alții,
  2021, „N:M transposable masks”); dacă învață la fel e o întrebare pentru R1. Corectez astfel planul („2 din 3 înmulțiri”): **1 din 3
  sigur, 2 din 3 doar cu mască transpozabilă**;
- **dW** (`dW = dYᵀ·X`): niciun operand nu e greutate → **nu** ajută.

Pe forma qkv (6 144 × 2 304 × 768, bloc 128 × 128, ca în `docs/C-169_I3_MM_S8_V9.md` §2.3):
- circuitele: 0,139 ms dens → **~0,070 ms** „rar” (de 2 ori, whitepaper);
- citirile din L2: A (W) 85 MB → 42,5 MB valori + ~10,6 MB metadate (4 biți la fiecare 4 valori) ≈ **53 MB**; B rămâne 85 MB →
  170 → **~138 MB** (÷1,23) → 0,13–0,21 ms devin **0,11–0,17 ms**;
- scrierea lui C (0,11 ms la qkv) nu se schimbă; în plus, cu W pe locul lui A ieșirea iese transpusă → coada de scriere se rescrie.
- Deci, cât timp L2-ul e plafonul la int8 (cum prezice I3), o înmulțire „înainte” ar câștiga **~×1,1–1,2**, nu ×2. Pe pasul întreg
  (unde „înainte” e o treime din înmulțiri) câștigul ar fi de ordinul procentelor.
- **Verificat cu os-531** (cifrele au venit în timpul sesiunii, `docs/C-169_OS531_I3.md`): `mm_s8_v9n_nt` qkv **0,320 ms**, dX 0,242,
  dW 0,268 (MĂSURAT). qkv − dX = 0,078 ms ≈ diferența lui C scris; restul ~0,20 ms ≈ 170 MB la ~0,85 TB/s → **L2-ul e plafonul,
  nu circuitele** (DEDUS). Cu „rar”: qkv ≈ 0,11 (C) + ~0,16–0,17 (138 MB) ≈ **~0,28 ms, ×1,14**; pe pasul de ~109 ms (azi f16)
  sau ~55–70 ms (estimarea centrului cu 8 biți), toate înmulțirile „înainte” ale pasului ar câștiga împreună **de ordinul a 1 ms**,
  adică **~1–2 %** (DEDUS, ordin de mărime; cifra exactă cere lista pasului pe 8 biți, care încă nu există). La pragul de ~2 % din §5.3.

## 5. Ce urmează și condițiile (nimic nu pornește automat)

1. **R1 la Kronos** (laboratorul, fără nicio grijă legală): greutățile ținute „2 din 4” de la zero — o dată doar pe intrare (ajută
   „înainte”), o dată cu mască transpozabilă (ajută și dX); aceleași praguri ca P-II. Dacă R1 pică → piciorul III se închide aici.
2. ~~P-I (int8 dens) trebuie să treacă~~ **a trecut** pe os-531 (3 din 3, ×2,6–5,1): „rar” ar avea pe ce sta (`mm_s8_v9n_nt`).
3. **Socoteala refăcută** cu timpii os-531 (§4): ~1–2 % pe pas, la prag → **propunem sertarul** până se schimbă plafonul.
4. **Abia apoi, cu un „da” separat al lui Adrian**, proba D6. De ce un „da” separat: ar trimite plăcii cuvinte de instrucțiune pe care
   nu le-a mai văzut nimeni la noi. Regula noastră interzice scrieri în **registre** necunoscute; un cuvânt de instrucțiune nu e un
   registru, dar riscul seamănă (placa poate opri canalul cu „instrucțiune ilegală”; ieșirea e resetarea FLR din C-151, verificată pe
   placă). Cum ar arăta proba, scrisă dinainte: un program mic per variantă, câte o lansare, fiecare cu oracolul lui; trei rezultate
   posibile — eroare de instrucțiune, rezultat = densul (bitul nu face nimic), rezultat = oracolul „rar” (găsit); totul în spatele unei
   opțiuni oprite implicit, prin Release-ul OS, cu Adrian de față, cu paza termică pornită.
5. `stare` pentru C-169 III: **gata (document)**. Niciun cod nou; nimic nou pentru placă.

## Surse
- PTX ISA (documentație publică NVIDIA), „Sparse Matrix Multiply-Accumulate” (`mma.sp`):
  https://docs.nvidia.com/cuda/parallel-thread-execution/index.html — **necitită în această sesiune** (acces refuzat), de confirmat §1.
- LLVM (Apache-2.0 cu excepția LLVM), citit ca specificație, nimic copiat: `llvm/include/llvm/IR/IntrinsicsNVVM.td`,
  `llvm/test/CodeGen/NVPTX/wmma.py` — https://github.com/llvm/llvm-project (ramura `main`, 30 nov 2026).
- Mesa 26.3.1 (MIT), citit: `src/nouveau/compiler/nak/{ir.rs, sm70_encode.rs, from_nir.rs}`, `src/compiler/nir/nir_intrinsics.py`,
  `src/compiler/spirv/spirv.core.grammar.json` — https://archive.mesa3d.org/mesa-26.3.1.tar.xz.
- NVIDIA Ampere GA102 GPU Architecture Whitepaper, Anexa A (cifrele „rar”):
  https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf
- I. Hubara și alții, „Accelerated Sparse Neural Training: A Provable and Efficient Method to Find N:M Transposable Masks” (NeurIPS 2021) —
  doar ideea măștii transpozabile, din cunoaștere generală, necitită în această sesiune.
- Notele noastre: `docs/C-169_I3_MM_S8_V9.md` (octeții din L2, plafonul), `docs/B1_IMMA.md`, hub `idei/2026-11-29-centru-calcul-propriu.md`.
