from database import get_vector_store

db = get_vector_store()
# Veritabanında "cayma hakkı" ve "mesafeli sözleşme" kelimelerini aratıyoruz
sonuclar = db.vector_store.similarity_search("cayma hakkı 14 gün mesafeli sözleşme", k=3)

print("--- VERİTABANI İÇERİK KONTROLÜ ---")
if not sonuclar:
    print("UYARI: Veritabanı tamamen boş!")
else:
    for i, doc in enumerate(sonuclar):
        print(f"\n[{i+1}. Doküman Özeti]: {doc.page_content[:200]}...")