"""
Профессиональная система RAG (Retrieval-Augmented Generation) 
для работы с PDF документами с кешированием результатов
"""

import os
import re
import json
import pickle
import hashlib
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path
import logging

import pandas as pd
import numpy as np
from tqdm import tqdm
import fitz
from pypdf import PdfReader
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class RAGConfig:
    """Конфигурация для RAG системы"""
    chunk_size: int = 3000
    chunk_overlap: int = 600
    min_chunk_length: int = 300
    
    embedding_model: str = "intfloat/multilingual-e5-large"
    
    top_k: int = 5
    
    llm_model: str = "Qwen/Qwen3-32B"
    hf_token: str = "yourtoken"
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    do_sample: bool = False
    load_in_8bit: bool = True
    device_map: str = "auto"
    
    cache_dir: str = "cache"
    use_cache: bool = True
    
    think_mode: bool = True
    
    system_prompt: str = """Используй следующую информацию для ответа на вопрос пользователя.
Если ты не знаешь ответа, просто скажи, что не знаешь, не пытайся придумать ответ.
ОТВЕЧАЙ НА РУССКОМ!

Контекст:
{context}

Вопрос: {query}

Сначала обдумай вопрос и доступную информацию в секции <thinking>...</thinking>, а затем дай окончательный ответ.

<thinking>
Проанализируй вопрос и рассмотри доступную информацию из контекста для формулировки логичного ответа.
</thinking>

Ответ:"""

    system_prompt_no_think: str = """Используй следующую информацию для ответа на вопрос пользователя.
Если ты не знаешь ответа, просто скажи, что не знаешь, не пытайся придумать ответ.
ОТВЕЧАЙ НА РУССКОМ!

Контекст:
{context}

Вопрос: {query}
Ответ:"""
    
    pdf_dir: str = "pdf_files"
    output_dir: str = "output"
    
    def __post_init__(self):
        """Создаем необходимые директории"""
        Path(self.cache_dir).mkdir(exist_ok=True)
        Path(self.output_dir).mkdir(exist_ok=True)


class RAGSystem:
    """Профессиональная система RAG для работы с PDF документами"""
    
    def __init__(self, config: RAGConfig):
        self.config = config
        self.embedding_model = None
        self.llm_model = None
        self.tokenizer = None
        self.llm_pipeline = None
        self.index = None
        self.chunks_df = None
        
        logger.info(f"Инициализирована RAG система")

        if not self.load_knowledge_base():
            print("База знаний не найдена")
            print("Строим базу знаний...")
            self.build_knowledge_base()
            print("База знаний готова!")
        else:
            print("База знаний загружена!")
            
    
    # ========== МЕТОДЫ УПРАВЛЕНИЯ КЕШИРОВАНИЕМ ==========

    def _get_cache_path(self, cache_type: str, identifier: str) -> Path:
        """Получить путь к файлу кеша"""
        cache_hash = hashlib.md5(identifier.encode()).hexdigest()
        return Path(self.config.cache_dir) / f"{cache_type}_{cache_hash}.pkl"
    
    def _save_to_cache(self, cache_type: str, identifier: str, data: Any):
        """Сохранить данные в кеш"""
        if not self.config.use_cache:
            return
        
        cache_path = self._get_cache_path(cache_type, identifier)
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(data, f)
            logger.debug(f"Данные сохранены в кеш: {cache_path}")
        except Exception as e:
            logger.warning(f"Не удалось сохранить в кеш {cache_path}: {e}")
    
    def _load_from_cache(self, cache_type: str, identifier: str) -> Optional[Any]:
        """Загрузить данные из кеша"""
        if not self.config.use_cache:
            return None
        
        cache_path = self._get_cache_path(cache_type, identifier)
        if not cache_path.exists():
            return None
        
        try:
            with open(cache_path, 'rb') as f:
                data = pickle.load(f)
            logger.debug(f"Данные загружены из кеша: {cache_path}")
            return data
        except Exception as e:
            logger.warning(f"Не удалось загрузить из кеша {cache_path}: {e}")
            return None

    def clear_cache(self, cache_type: Optional[str] = None):
        """Очистка кеша"""
        cache_dir = Path(self.config.cache_dir)
        
        if cache_type:
            pattern = f"{cache_type}_*.pkl"
        else:
            pattern = "*.pkl"
        
        deleted_count = 0
        for cache_file in cache_dir.glob(pattern):
            try:
                cache_file.unlink()
                deleted_count += 1
            except Exception as e:
                logger.warning(f"Не удалось удалить файл кеша {cache_file}: {e}")
        
        logger.info(f"Удалено {deleted_count} файлов кеша")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Получение информации о кеше"""
        cache_dir = Path(self.config.cache_dir)
        
        if not cache_dir.exists():
            return {"total_files": 0, "total_size": 0, "cache_types": {}}
        
        cache_files = list(cache_dir.glob("*.pkl"))
        total_size = sum(f.stat().st_size for f in cache_files)
        
        cache_types = {}
        for cache_file in cache_files:
            cache_type = cache_file.name.split('_')[0]
            if cache_type not in cache_types:
                cache_types[cache_type] = {"count": 0, "size": 0}
            
            cache_types[cache_type]["count"] += 1
            cache_types[cache_type]["size"] += cache_file.stat().st_size
        
        return {
            "total_files": len(cache_files),
            "total_size": total_size,
            "cache_types": cache_types
        } 

    # ========== МЕТОДЫ ОБРАБОТКИ PDF ФАЙЛОВ ==========
    
    def extract_text_with_structure(self, pdf_path: str) -> List[Dict[str, Any]]:
        """Извлечение текста из PDF с сохранением структуры по страницам"""
        cache_id = f"pdf_text_{Path(pdf_path).name}_{os.path.getmtime(pdf_path)}"
        cached_result = self._load_from_cache("pdf_text", cache_id)
        if cached_result is not None:
            return cached_result
        
        try:
            doc = fitz.open(pdf_path)
            text_by_pages = []

            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text()
                text_by_pages.append({
                    'page_num': page_num + 1,
                    'text': text
                })
            
            doc.close()
            self._save_to_cache("pdf_text", cache_id, text_by_pages)
            return text_by_pages
            
        except Exception as e:
            logger.error(f"Ошибка при извлечении текста из {pdf_path}: {e}")
            return []
    
    def process_pdf_files(self, pdf_dir: Optional[str] = None) -> pd.DataFrame:
        """Обработка всех PDF файлов в директории"""
        if pdf_dir is None:
            pdf_dir = self.config.pdf_dir
        
        cache_id = f"processed_pdfs_{pdf_dir}_{self._get_dir_hash(pdf_dir)}"
        cached_result = self._load_from_cache("processed_pdfs", cache_id)
        if cached_result is not None:
            return cached_result
        
        results = []

        if not os.path.exists(pdf_dir):
            logger.error(f"Директория {pdf_dir} не существует")
            return pd.DataFrame()

        pdf_files = [f for f in os.listdir(pdf_dir) if f.lower().endswith('.pdf')]
        
        for filename in tqdm(pdf_files, desc="Обработка PDF файлов"):
            file_path = os.path.join(pdf_dir, filename)
            try:
                reader = PdfReader(file_path)
                metadata = reader.metadata

                text_by_pages = self.extract_text_with_structure(file_path)

                for page_data in text_by_pages:
                    results.append({
                        'filename': filename,
                        'title': metadata.title if metadata and metadata.title else filename,
                        'page': page_data['page_num'],
                        'text': page_data['text']
                    })
            except Exception as e:
                logger.error(f"Ошибка при обработке {filename}: {e}")

        if not results:
            logger.warning("Не удалось извлечь данные из PDF-файлов")
            return pd.DataFrame()

        df = pd.DataFrame(results)
        self._save_to_cache("processed_pdfs", cache_id, df)
        return df
    
    def _get_dir_hash(self, directory: str) -> str:
        """Получить хеш директории на основе файлов и их времени изменения"""
        if not os.path.exists(directory):
            return "empty"
        
        files_info = []
        for filename in sorted(os.listdir(directory)):
            if filename.lower().endswith('.pdf'):
                file_path = os.path.join(directory, filename)
                files_info.append(f"{filename}_{os.path.getmtime(file_path)}")
        
        return hashlib.md5("_".join(files_info).encode()).hexdigest()
    
    def chunk_text(self, text: str, chunk_size: Optional[int] = None, 
                   overlap: Optional[int] = None) -> List[str]:
        """Разбиение текста на чанки с перекрытием"""
        if chunk_size is None:
            chunk_size = self.config.chunk_size
        if overlap is None:
            overlap = self.config.chunk_overlap
        
        chunks = []
        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))

            if end < len(text):
                last_space = text.rfind(' ', start, end)
                if last_space != -1:
                    end = last_space + 1

            chunks.append(text[start:end])
            start = end - overlap if end - overlap > start else end

        return chunks
    
    def extract_section_title(self, text: str) -> Optional[str]:
        """Извлечение заголовка раздела из текста"""
        section_patterns = [
            r'^\s*(\d+\.\s+[A-ZА-Я].*?)$',
            r'^\s*([A-ZА-Я][A-ZА-Яa-zа-я\s]+)$'
        ]

        for pattern in section_patterns:
            matches = re.findall(pattern, text, re.MULTILINE)
            if matches:
                return matches[0].strip()

        return None
    
    def create_chunks_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Создание DataFrame с чанками текста"""
        cache_id = f"chunks_{self._dataframe_hash(df)}_{self.config.chunk_size}_{self.config.chunk_overlap}"
        cached_result = self._load_from_cache("chunks", cache_id)
        if cached_result is not None:
            return cached_result
        
        chunked_data = []

        for _, row in df.iterrows():
            chunks = self.chunk_text(row['text'])
            for i, chunk in enumerate(chunks):
                if len(chunk.strip()) > self.config.min_chunk_length:
                    chunked_data.append({
                        'filename': row['filename'],
                        'title': row['title'],
                        'page': row['page'],
                        'chunk_id': i + 1,
                        'text': chunk
                    })

        chunked_df = pd.DataFrame(chunked_data)
        
        if not chunked_df.empty:
            chunked_df['section_title'] = chunked_df['text'].apply(self.extract_section_title)
            chunked_df['source_file'] = chunked_df['filename']
            chunked_df['page_number'] = chunked_df['page']
        
        self._save_to_cache("chunks", cache_id, chunked_df)
        return chunked_df
    
    def _dataframe_hash(self, df: pd.DataFrame) -> str:
        """Получить хеш DataFrame"""
        return hashlib.md5(str(df.values.tobytes()).encode()).hexdigest()[:16]

    # ========== МЕТОДЫ УПРАВЛЕНИЯ ЭМБЕДДИНГАМИ ==========

    def load_embedding_model(self) -> SentenceTransformer:
        """Загрузка модели для создания эмбеддингов"""
        if self.embedding_model is None:
            logger.info(f"Загрузка модели эмбеддингов: {self.config.embedding_model}")
            self.embedding_model = SentenceTransformer(self.config.embedding_model)
        return self.embedding_model
    
    def create_embeddings(self, texts: List[str]) -> np.ndarray:
        """Создание эмбеддингов для списка текстов"""
        texts_hash = hashlib.md5(str(texts).encode()).hexdigest()
        cache_id = f"embeddings_{self.config.embedding_model}_{texts_hash}"
        
        cached_result = self._load_from_cache("embeddings", cache_id)
        if cached_result is not None:
            return cached_result
        
        model = self.load_embedding_model()
        logger.info(f"Создание эмбеддингов для {len(texts)} текстов")
        embeddings = model.encode(texts, show_progress_bar=True)
        
        self._save_to_cache("embeddings", cache_id, embeddings)
        return embeddings
    
    def create_vector_index(self, embeddings: np.ndarray) -> faiss.Index:
        """Создание векторного индекса FAISS"""
        embeddings_np = np.array(embeddings).astype('float32')
        dimension = embeddings_np.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings_np)
        return index
    
    def build_knowledge_base(self, pdf_dir: Optional[str] = None, 
                           save_artifacts: bool = True) -> Tuple[pd.DataFrame, faiss.Index]:
        """Построение базы знаний из PDF файлов"""
        logger.info("Начинаем построение базы знаний")
        
        df = self.process_pdf_files(pdf_dir)
        if df.empty:
            raise ValueError("Не удалось извлечь данные из PDF файлов")
        
        self.chunks_df = self.create_chunks_dataframe(df)
        if self.chunks_df.empty:
            raise ValueError("Не удалось создать чанки текста")
        
        texts = self.chunks_df['text'].tolist()
        embeddings = self.create_embeddings(texts)
        
        self.index = self.create_vector_index(embeddings)
        
        self.chunks_df['embedding_id'] = range(len(self.chunks_df))
        
        if save_artifacts:
            output_dir = Path(self.config.output_dir)
            
            index_path = output_dir / "faiss_index.bin"
            faiss.write_index(self.index, str(index_path))
            logger.info(f"Индекс сохранен: {index_path}")
            
            df_path = output_dir / "chunked_text_with_embedding_ids.csv"
            self.chunks_df.to_csv(df_path, index=False)
            logger.info(f"DataFrame сохранен: {df_path}")
        
        logger.info(f"База знаний построена: {len(self.chunks_df)} чанков")
        return self.chunks_df, self.index
    
    def load_knowledge_base(self) -> bool:
        """Загрузка готовой базы знаний"""
        try:
            output_dir = Path(self.config.output_dir)
            
            index_path = output_dir / "faiss_index.bin"
            if index_path.exists():
                self.index = faiss.read_index(str(index_path))
            else:
                return False
            
            df_path = output_dir / "chunked_text_with_embedding_ids.csv"
            if df_path.exists():
                self.chunks_df = pd.read_csv(df_path)
            else:
                return False
            
            logger.info("База знаний загружена из сохраненных файлов")
            return True
            
        except Exception as e:
            logger.error(f"Ошибка при загрузке базы знаний: {e}")
            return False
    
    def search_similar_documents(self, query_text: str, 
                               top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """Поиск похожих документов по запросу"""
        if top_k is None:
            top_k = self.config.top_k
        
        if self.index is None or self.chunks_df is None:
            raise ValueError("База знаний не загружена. Используйте build_knowledge_base() или load_knowledge_base()")
        
        model = self.load_embedding_model()
        query_embedding = model.encode([query_text])[0].reshape(1, -1).astype('float32')
        
        distances, indices = self.index.search(query_embedding, top_k)
        
        results = []
        for idx in indices[0]:
            if idx < len(self.chunks_df):
                chunk_data = self.chunks_df[self.chunks_df['embedding_id'] == idx].iloc[0]
                results.append({
                    'text': chunk_data['text'],
                    'metadata': {
                        'filename': chunk_data['filename'],
                        'page': chunk_data['page'],
                        'section_title': chunk_data.get('section_title', '') or ''
                    }
                })
        
        return results
    
    # ========== МЕТОДЫ УПРАВЛЕНИЯ THINK РЕЖИМОМ ==========
    
    def set_think_mode(self, think_mode: bool):
        """
        Включить или выключить think режим
        
        Args:
            think_mode: True для включения режима размышления, False для отключения
        """
        self.config.think_mode = think_mode
        mode_text = "включен" if think_mode else "выключен"
        logger.info(f"Think режим {mode_text}")
    
    def get_think_mode(self) -> bool:
        """
        Получить текущий статус think режима
        
        Returns:
            True если think режим включен, False если выключен
        """
        return self.config.think_mode
    
    def toggle_think_mode(self) -> bool:
        """
        Переключить think режим на противоположный
        
        Returns:
            Новый статус think режима
        """
        new_mode = not self.config.think_mode
        self.set_think_mode(new_mode)
        return new_mode
    
    def get_think_mode_info(self) -> Dict[str, Any]:
        """
        Получить информацию о think режиме
        
        Returns:
            Словарь с информацией о режиме
        """
        return {
            'think_mode_enabled': self.config.think_mode,
        }
    
    # ========== МЕТОДЫ ГЕНЕРАЦИИ ОТВЕТОВ ==========
    
    def load_llm_model(self):
        """Загрузка LLM модели"""
        if self.llm_model is None:
            logger.info(f"Загрузка LLM модели: {self.config.llm_model}")
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.llm_model, 
                token=self.config.hf_token
            )
            
            self.llm_model = AutoModelForCausalLM.from_pretrained(
                self.config.llm_model,
                torch_dtype=torch.float16,
                load_in_8bit=self.config.load_in_8bit,
                device_map=self.config.device_map,
                llm_int8_enable_fp32_cpu_offload=True,
                token=self.config.hf_token,
                attn_implementation="flash_attention_2"
            )
            
            self.llm_pipeline = pipeline(
                "text-generation",
                model=self.llm_model,
                tokenizer=self.tokenizer,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                do_sample=self.config.do_sample,
                top_p=self.config.top_p,
                repetition_penalty=self.config.repetition_penalty
            )

    def generate_response(self, query: str, context_docs: List[Dict[str, Any]]) -> str:
        """Генерация ответа с использованием LLM"""
        context_text = "\n\n".join([doc['text'] for doc in context_docs])
        
        cache_components = [query, context_text, str(self.config.think_mode)]
        cache_key = hashlib.md5("_".join(cache_components).encode()).hexdigest()
        
        cached_result = self._load_from_cache("llm_response", cache_key)
        if cached_result is not None:
            return cached_result
        
        if self.llm_pipeline is None:
            self.load_llm_model()
        
        if self.config.think_mode:
            prompt = self.config.system_prompt.format(
                context=context_text,
                query=query
            )
        else:
            prompt = self.config.system_prompt_no_think.format(
                context=context_text,
                query=query
            )
        
        logger.info("Генерация ответа...")
        response = self.llm_pipeline(prompt)[0]['generated_text']
        
        if self.config.think_mode:
            answer_start_idx = response.find("Ответ:")
            if answer_start_idx != -1:
                answer = response[answer_start_idx + len("Ответ:"):].strip()
            else:
                answer = response.strip()
        else:
            answer = response.split("Ответ:")[-1].strip()
        
        self._save_to_cache("llm_response", cache_key, answer)
        
        return answer
    
    def process_query(self, query: str, verbose: bool = True) -> Dict[str, Any]:
        """Полная обработка запроса пользователя"""
        if verbose:
            logger.info(f"Обработка запроса: {query}")
        
        if verbose:
            logger.info("Поиск релевантных документов...")
        relevant_docs = self.search_similar_documents(query)
        
        if verbose:
            logger.info("Найденные релевантные документы:")
            for i, doc in enumerate(relevant_docs):
                logger.info(f"{i+1}. Файл: {doc['metadata']['filename']}, "
                           f"стр. {doc['metadata']['page']}, "
                           f"раздел: {doc['metadata']['section_title']}")
        
        answer = self.generate_response(query, relevant_docs)
        
        sources = []
        for doc in relevant_docs:
            source = {
                "file": doc['metadata']['filename'],
                "page": doc['metadata']['page'],
                "section": doc['metadata'].get('section_title', '')
            }
            sources.append(source)
        
        result = {
            "query": query,
            "answer": answer,
            "sources": sources,
            "relevant_docs": relevant_docs,
            "think_mode_enabled": self.config.think_mode
        }
        
        return result
