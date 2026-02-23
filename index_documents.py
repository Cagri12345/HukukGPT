"""HukukGPT için doküman indeksleme ve vektör veritabanı oluşturma betiği.

Belirtilen dizindeki .docx dosyalarını okur, anlamsal bütünlüğü koruyarak
parçalara (chunk) böler ve tekrar eden verileri engelleyerek (hash-based)
ChromaDB vektör veritabanına kaydeder.
"""

import sys
import argparse
from pathlib import Path

# Proje kök dizinini yola ekle (import hatalarını önlemek için)
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from config import settings, create_directories
from utils import HukukDocumentLoader, TurkHukukTextSplitter
from database import get_vector_store


def index_documents(documents_path: str = None, cleanup_mode: str = "incremental") -> None:
    """Dokümanları yükler, böler ve vektör veritabanına indeksler."""
    print("\n" + "=" * 60)
    print(" HUKUKGPT - VERİ İNDEKSLEME MOTORU (ETL PIPELINE)")
    print("=" * 60)

    create_directories()

    # 1. Doküman Yükleme (Extract)
    print("\n[1/3] Dokümanlar yükleniyor...")
    loader = HukukDocumentLoader(documents_path)
    documents = loader.load_docx_files()

    if not documents:
        print("HATA: Hiç doküman bulunamadı!")
        print(f"Lütfen .docx dosyalarınızı kontrol edin: {loader.documents_path}")
        return

    info = loader.get_document_info(documents)
    print(f"Başarılı: {len(info['file_names'])} dosya, {info['total_characters']:,} karakter okundu.")

    # 2. Metin Bölme (Transform)
    print("\n[2/3] Metinler yapısal parçalara (chunk) bölünüyor...")
    splitter = TurkHukukTextSplitter()
    chunks = splitter.split_documents(documents)
    print(f"Başarılı: Metinler {len(chunks)} yapısal parçaya ayrıldı.")

    # 3. Vektör Veritabanına Ekleme (Load)
    print("\n[3/3] Vektör veritabanına (ChromaDB) kayıt yapılıyor...")
    vector_store = get_vector_store()
    result = vector_store.add_documents(documents=chunks, cleanup=cleanup_mode)

    # 4. Özet Rapor
    print("\n" + "=" * 60)
    print(" İNDEKSLEME RAPORU")
    print("=" * 60)
    print(f" [+] Eklenen Yeni Parça : {result['num_added']}")
    print(f" [~] Atlanan (Mevcut)   : {result['num_skipped']}")
    print(f" [-] Silinen/Değişen    : {result['num_deleted']}")

    stats = vector_store.get_collection_stats()
    print(f"\nGüncel Veritabanı Hacmi: {stats['total_documents']} doküman")
    print("\nSistem kullanıma hazır! Sunucuyu başlatabilirsiniz.\n")


def clear_and_reindex() -> None:
    """Veritabanını tamamen siler ve sıfırdan indeksleme yapar."""
    print("\n[DİKKAT] Tüm vektör veritabanı silinip sıfırdan oluşturulacak!")
    confirm = input("Emin misiniz? (e/h): ")

    if confirm.lower() in ['e', 'evet', 'y', 'yes']:
        vector_store = get_vector_store()
        vector_store.clear_collection()
        index_documents(cleanup_mode="full")
    else:
        print("İşlem iptal edildi.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HukukGPT Veri İndeksleme Yöneticisi")
    parser.add_argument(
        "--mode",
        choices=["incremental", "full", "clear"],
        default="incremental",
        help="İndeksleme modu: incremental (sadece yeniler), full (sıfırdan), clear (temizle ve başla)"
    )
    parser.add_argument(
        "--path",
        type=str,
        help="Hedef doküman klasörü yolu (opsiyonel)"
    )

    args = parser.parse_args()

    if args.mode == "clear":
        clear_and_reindex()
    elif args.mode == "full":
        index_documents(documents_path=args.path, cleanup_mode="full")
    else:
        index_documents(documents_path=args.path, cleanup_mode="incremental")