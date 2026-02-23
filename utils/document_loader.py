"""Lokal dosya sisteminden hukuki dokümanları yükleyen modül.

Belirtilen dizindeki .docx formatındaki kanun ve mevzuat dosyalarını
okuyarak LangChain Document formatına dönüştürür.
"""

from pathlib import Path
from typing import List, Dict, Any

from langchain_community.document_loaders import DirectoryLoader, Docx2txtLoader
from langchain_core.documents import Document

from config.settings import settings


class HukukDocumentLoader:
    """Hukuk dokümanlarını yükleyen ve ön işlemden geçiren sınıf."""

    def __init__(self, documents_path: str = None) -> None:
        self.documents_path = Path(documents_path or settings.DOCUMENTS_PATH)

    def load_docx_files(self) -> List[Document]:
        """Belirtilen klasördeki tüm .docx dosyalarını yükler ve metadatalarını ayarlar."""
        if not self.documents_path.exists():
            self.documents_path.mkdir(parents=True, exist_ok=True)
            return []

        loader = DirectoryLoader(
            str(self.documents_path),
            glob="**/*.docx",
            loader_cls=Docx2txtLoader,
            show_progress=True,
            use_multithreading=True
        )

        try:
            documents = loader.load()

            for doc in documents:
                file_path = doc.metadata.get('source', '')
                file_name = Path(file_path).name
                doc.metadata['file_name'] = file_name
                doc.metadata['doc_type'] = 'hukuk_kanunu'

                try:
                    # Dosya isminden kanun numarasını ve temiz ismi ayıkla
                    import re
                    name_wo_ext = file_name.replace('.docx', '').strip()
                    name_parts = re.split(r'[ \-_]+', name_wo_ext)
                    
                    # İlk parça sayı içeriyorsa kanun numarasıdır
                    kanun_no = ''.join(filter(str.isdigit, name_parts[0]))
                    
                    if kanun_no:
                        doc.metadata['kanun_no'] = kanun_no
                        # "6098" ve "Sayılı" (veya "sayılı") kısımlarını atıp geri kalanını kanun ismi olarak al
                        if len(name_parts) > 2 and name_parts[1].lower() == 'sayılı':
                            clean_name = ' '.join(name_parts[2:])
                        elif len(name_parts) > 1:
                            clean_name = ' '.join(name_parts[1:])
                        else:
                            clean_name = name_wo_ext
                        
                        doc.metadata['kanun_adi'] = clean_name.strip() or name_wo_ext
                    else:
                        doc.metadata['kanun_adi'] = name_wo_ext
                except Exception:
                    doc.metadata['kanun_adi'] = file_name.replace('.docx', '').strip()

            return documents

        except Exception:
            return []

    def get_document_info(self, documents: List[Document]) -> Dict[str, Any]:
        """Yüklenen dokümanlar hakkında özet bilgi döndürür."""
        if not documents:
            return {
                'total_documents': 0,
                'total_characters': 0,
                'file_names': []
            }

        file_names = list({
            doc.metadata.get('file_name', 'Bilinmeyen')
            for doc in documents
        })

        total_characters = sum(len(doc.page_content) for doc in documents)

        return {
            'total_documents': len(documents),
            'total_characters': total_characters,
            'file_names': sorted(file_names)
        }