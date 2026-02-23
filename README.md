# HukukGPT

HukukGPT, Türk hukuk mevzuatına dayalı soruları yanıtlamak için tasarlanmış, **RAG (Retrieval-Augmented Generation)** mimarisiyle çalışan gelişmiş bir yapay zeka asistanıdır. Proje, yerel olarak çalışan güçlü dil modelleri ile bulut tabanlı embedding çözümlerini birleştirerek güvenli ve doğru bilgi getirme sağlar.

## 🚀 RAG Pipeline ve Kullanılan Teknolojiler

HukukGPT'nin her aşamasında en güncel teknolojiler ve hukuki metinlere özel optimizasyonlar kullanılmıştır:

### 1. Veri Hazırlama (Data Ingestion)
- **Teknoloji**: `docx2txt` & `Python Pathlib`
- **İşlem**: `.docx` formatındaki kanun metinleri ve mevzuatlar yapılandırılmış metin verisine dönüştürülür.

### 2. Metin Bölümleme (Text Splitting)
- **Teknoloji**: `LangChain RecursiveCharacterTextSplitter`
- **Özellik**: Hukuk metinleri için özel ayraçlar (`MADDE`, `BÖLÜM`, `KISIM`) tanımlanmıştır. Bu sayede maddeler anlam bütünlüğü korunarak parçalanır.
- **Parametreler**: 1200 karakterlik chunk boyutu ve 200 karakterlik overlap ile bağlam kaybı önlenir.

### 3. Vektörleştirme (Embeddings)
- **Teknoloji**: `OpenAI text-embedding-3-small`
- **Detay**: 1536 boyutlu vektör uzayı ile hukuki terimler arasındaki anlamsal ilişkiler yüksek doğrulukla yakalanır.

### 4. Vektör Veritabanı (Vector Store)
- **Teknoloji**: `ChromaDB`
- **İşlem**: Vektörleştirilen metin parçaları ve metaverileri (kanun adı vb.) kalıcı olarak diskte saklanır.

### 5. Bilgi Getirme (Retrieval) - **Hybrid Search**
- **Teknoloji**: `LangChain EnsembleRetriever`
- **Aşama 1 (BM25)**: Anahtar kelime bazlı (keyword search) arama. Özellikle madde numarası içeren sorgularda etkilidir.
- **Aşama 2 (Semantic)**: Anlamsal benzerlik araması.
- **Aşama 3 (Reranking/Weighting)**: BM25 (%55) ve Semantik (%45) ağırlıklandırma ile en alakalı 15 sonuç (k=15) bağlam olarak seçilir.

### 6. Üretim (Generation)
- **Teknoloji**: `Ollama` & `Qwen3:8b`
- **Altyapı**: LangChain Expression Language (LCEL) ile uçtan uca zincir yapısı.
- **Prompt Engineering**: Hukuk asistanına özel "Sistem Promptu" ve "Tavsiye" mekanizmaları ile güvenli yanıtlar üretilir.

### 7. Web Arayüzü ve API
- **Backend**: `Flask` (Python)
- **Frontend**: Vanilla JS, HTML, CSS (Modern & Premium Tasarım)
- **Güvenlik**: `Flask-Limiter` ile hız sınırı (rate limiting).

---

## 🛠️ Kurulum

### Gereksinimler
- Python 3.10+
- [Ollama](https://ollama.com/) (Qwen3:8b modeli yüklü olmalı)
- OpenAI API Anahtarı (Embedding için)

### Adımlar
1. Depoyu klonlayın:
   ```bash
   git clone https://github.com/Cagri12345/HukukGPT.git
   cd HukukGPT
   ```
2. Sanal ortam oluşturun ve paketleri yükleyin:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows için: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. `.env` dosyasını oluşturun:
   ```env
   OPENAI_API_KEY=your_api_key_here
   OLLAMA_BASE_URL=http://localhost:11434
   LLM_MODEL_NAME=qwen3:8b
   ```
4. Veritabanını hazırlayın (İlk seferde):
   ```bash
   python index_documents.py
   ```
5. Uygulamayı başlatın:
   ```bash
   python server.py
   ```

---

## ⚖️ Yasal Uyarı
Bu asistan yalnızca bilgilendirme amaçlıdır. Verilen yanıtlar hukuki tavsiye niteliği taşımaz. Kesin sonuçlar için profesyonel bir hukukçuya danışılması önerilir.
