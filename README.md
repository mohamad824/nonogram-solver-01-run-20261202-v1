# Nonogram Solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/mohamad824/nonogram-solver-01-run-20261202-v1/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/mohamad824/nonogram-solver-01-run-20261202-v1/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

Solver nonogram orisinal: line solving DP eksak, propagasi antrean, probing kontradiksi, dan pencarian DFS berbudget kerja deterministik.

## Pendekatan

Setiap garis diselesaikan secara eksak dengan DP automaton blok (forward reachable + backward feasible), sehingga sel yang terisi/kosong di semua penyelesaian garis terdeteksi dan kontradiksi tertangkap; hasil DP di-memoize per isi garis. Propagasi antrean menerapkan sel terpaksa ke garis tegak lurus hingga fixed point. Pesan belief-propagation (odds baris/kolom dari DP terbobot) memandu pencarian: cabang penempatan utuh pada garis terketat, batch desimasi sel paling yakin (lebih kecil di dekat inti), probing kontradiksi yang aktif begitu inti tak diketahui ≤55% grid (dibatasi 400–2000 sel, termasuk kedalaman-2 di inti keras), phase saving ke grid parsial terbaik, dan restart Luby deterministik yang bergantian antara root dan grid parsial terbaik. Budget pencarian berbasis penghitung kerja (bukan jam dinding), dialokasikan dua fase: propagasi+probing untuk semua puzzle, lalu pencarian untuk puzzle tersisa urut sel tak diketahui menaik dengan bobot yang mengikuti grid parsial terbaik tiap puzzle sehingga puzzle terdekat ke solusi menarik porsi terbesar. Program selalu menulis grid format-valid untuk setiap instance.

## Cara menjalankan

```sh
node main.ts [inputRoot] [outputRoot]
```

Tanpa argumen, root ditemukan secara deterministik: kandidat input pertama yang berisi subdirektori instance (direktori berisi `puzzle.txt`) dari variabel environment harness `MAKEFUN_INPUT_DIR` (bila ter-set), `/input`, `input` relatif direktori kerja, `../input` relatif lokasi `main.ts`, lalu `input` di samping `main.ts` (fallback: `MAKEFUN_INPUT_DIR` bila ter-set, selain itu `/input`); output adalah `MAKEFUN_OUTPUT_DIR` bila ter-set, selain itu `/output` untuk input `/input` atau direktori `output` bersebelahan dengan input terpilih. Kedua variabel environment itu hanya dipakai untuk menemukan path input/output, tidak pernah sebagai sumber variasi output. Program membaca `<inputRoot>/<id>/puzzle.txt` untuk setiap subdirektori instance dan menulis `<outputRoot>/<id>/solution.txt` (membuat direktorinya sendiri). Membutuhkan Node 22; hanya modul bawaan Node yang dipakai.

Bounty: https://make.fun/bounty/nonogram-solver-01-run-20261202
