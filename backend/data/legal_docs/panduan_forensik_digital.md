# Panduan Ringkas Forensik Digital & Penanganan Barang Bukti Elektronik

> Materi edukatif untuk konteks investigasi forensik siber di Indonesia.

## Prinsip Dasar Forensik Digital

1. **Keaslian (Integrity)**: barang bukti elektronik tidak boleh berubah sejak
   diperoleh. Integritas dijaga dengan *hashing* (mis. SHA-256) saat akuisisi.
2. **Rantai Pengawasan (Chain of Custody)**: setiap perpindahan dan akses
   terhadap barang bukti harus terdokumentasi (siapa, kapan, apa, mengapa).
3. **Dapat Diulang (Repeatability)**: prosedur pemeriksaan harus dapat diulang
   oleh ahli lain dan menghasilkan kesimpulan yang sama.
4. **Minimalisasi Perubahan**: gunakan *write blocker* dan bekerja pada salinan
   forensik (image), bukan media asli.

## Tahapan Investigasi

1. **Identifikasi** sumber bukti potensial (server, endpoint, log jaringan,
   perangkat seluler).
2. **Preservasi/Akuisisi**: membuat *bit-by-bit image*, mencatat nilai hash.
3. **Analisis**: pemeriksaan log, timeline, artefak sistem, korelasi peristiwa.
4. **Dokumentasi & Pelaporan**: menyusun temuan secara objektif.
5. **Presentasi**: menyajikan bukti di pengadilan sesuai Pasal 5 UU ITE.

## Jenis Log yang Relevan dalam Investigasi

- **Log Autentikasi**: `login_success`, `login_failed` — mendeteksi upaya akses
  tidak sah atau *brute force*.
- **Log Akses Berkas**: `file_access` — menelusuri siapa membuka/mengubah data.
- **Log Jaringan**: koneksi VPN, *port scan*, alamat IP sumber/tujuan, negara
  asal — mendeteksi pergerakan lateral dan komunikasi mencurigakan.
- **Indikator Eksfiltrasi**: `data_exfiltration`, volume `bytes_transferred`
  besar ke tujuan tak dikenal — indikasi pencurian data (terkait Pasal 32).
- **Indikator Malware**: `malware_detected`, `privilege_escalation` — terkait
  gangguan sistem (Pasal 33) dan akses ilegal (Pasal 30).

## Kaitan Temuan Teknis dengan Pasal UU ITE

| Temuan Teknis                              | Pasal Relevan |
|--------------------------------------------|---------------|
| Login tanpa hak / penjebolan sistem        | Pasal 30      |
| Penyadapan transmisi data                  | Pasal 31      |
| Perubahan/penghapusan/pemindahan data      | Pasal 32      |
| Serangan yang melumpuhkan sistem           | Pasal 33      |
| Pemalsuan dokumen elektronik               | Pasal 35      |

## Tingkat Keparahan (Severity)

- **critical**: berdampak luas, perlu eskalasi segera (mis. ransomware aktif,
  eksfiltrasi data masif).
- **high**: indikasi kompromi nyata (privilege escalation, akses ilegal sukses).
- **medium**: aktivitas mencurigakan yang perlu ditindaklanjuti.
- **low**: anomali minor / informasi.
