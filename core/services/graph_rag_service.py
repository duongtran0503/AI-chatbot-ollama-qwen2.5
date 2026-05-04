import os
import tempfile
import logging
import re
import time
import random
from typing import Dict, Any, List, Optional
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.documents import Document
import networkx as nx

logger = logging.getLogger(__name__)


class GraphRAGService:
    """Graph RAG Service - Kết hợp đồ thị tri thức với vector retrieval"""

    def __init__(self):
        self.vector_store = None
        self.retriever = None
        self.chain = None
        self.embedding_model = None
        self.llm = None
        self.graph = None
        self.cache = {}
        self.cache_timestamp = {}
        self.current_file_type = None
        self.current_file_name = None

        # Cấu hình chunk mặc định
        self.chunk_size = 900
        self.chunk_overlap = 80

        self._init_embedding_model()
        self._init_llm()

    def _init_embedding_model(self):
        self.embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True, 'batch_size': 64}
        )
        print("✓ Graph RAG - Embedding model sẵn sàng")

    def _init_llm(self):
        """Cấu hình 1.5B tối ưu tốc độ + tự nhiên"""
        self.llm = Ollama(
            model="qwen2.5:1.5b",
            base_url="http://localhost:11434",
            temperature=0.35,
            top_p=0.88,
            repeat_penalty=1.12,
            num_predict=380,
            num_ctx=1536,
            num_thread=4,
        )
        print("✓ Graph RAG - Ollama qwen2.5:1.5b đã tối ưu tốc độ")

    def _get_file_type(self, file_name: str) -> str:
        """Xác định loại file dựa trên phần mở rộng"""
        ext = file_name.lower().split('.')[-1]
        if ext == 'pdf':
            return 'pdf'
        elif ext == 'docx':
            return 'docx'
        else:
            return 'unknown'

    def _load_document(self, file_path: str, file_type: str) -> List[Document]:
        """Load document dựa trên loại file (PDF hoặc DOCX)"""
        if file_type == 'pdf':
            loader = PDFPlumberLoader(file_path)
            documents = loader.load()
            for i, doc in enumerate(documents):
                if 'page' not in doc.metadata:
                    doc.metadata['page'] = i + 1
                doc.metadata['file_type'] = 'pdf'
            return documents
        elif file_type == 'docx':
            loader = Docx2txtLoader(file_path)
            documents = loader.load()
            for i, doc in enumerate(documents):
                doc.metadata['page'] = i + 1
                doc.metadata['file_type'] = 'docx'
            return documents
        else:
            raise ValueError(f"Không hỗ trợ loại file: {file_type}")

    def _build_graph(self, chunks: List[Document]):
        """Xây dựng đồ thị tri thức từ chunks"""
        self.graph = nx.DiGraph()

        # Thêm nodes cho chunks
        for i, doc in enumerate(chunks):
            node_id = f"chunk_{i}"
            self.graph.add_node(node_id,
                              type="chunk",
                              text=doc.page_content,
                              meta=doc.metadata,
                              page=doc.metadata.get('page', 0))

        # Thêm edges cho mối quan hệ "next" (chunk kế tiếp)
        for i in range(len(chunks) - 1):
            self.graph.add_edge(f"chunk_{i}", f"chunk_{i+1}",
                              relation="next",
                              weight=1.0)

        # Thêm nodes cho entities (từ khóa quan trọng)
        entities = self._extract_entities(chunks)
        for entity in entities:
            entity_id = f"entity_{entity.lower().replace(' ', '_')}"
            if not self.graph.has_node(entity_id):
                self.graph.add_node(entity_id,
                                  type="entity",
                                  name=entity,
                                  mentions=0)

        # Thêm edges giữa chunks và entities
        for i, doc in enumerate(chunks):
            chunk_node = f"chunk_{i}"
            chunk_text = doc.page_content.lower()

            for entity in entities:
                if entity.lower() in chunk_text:
                    entity_id = f"entity_{entity.lower().replace(' ', '_')}"
                    if self.graph.has_edge(chunk_node, entity_id):
                        self.graph[chunk_node][entity_id]['weight'] += 1
                    else:
                        self.graph.add_edge(chunk_node, entity_id,
                                          relation="mentions",
                                          weight=1)

                    self.graph.nodes[entity_id]['mentions'] += 1

        print(f"✓ Đồ thị tri thức đã xây dựng: {len(self.graph.nodes)} nodes, {len(self.graph.edges)} edges")

    def _extract_entities(self, chunks: List[Document]) -> List[str]:
        """Trích xuất entities từ chunks"""
        entities = set()

        patterns = [
            r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',
            r'\b\d+(?:\.\d+)?(?:\s*(?:%|USD|VNĐ|đồng|triệu|tỷ))\b',
            r'\b[A-Za-z]+(?:\s+[A-Za-z]+)*\b(?=\s*[:])',
        ]

        for doc in chunks:
            text = doc.page_content
            for pattern in patterns:
                matches = re.findall(pattern, text)
                entities.update(matches)

        stop_words = {'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'an', 'a'}
        filtered_entities = [e for e in entities if len(e) >= 3 and e.lower() not in stop_words]

        return list(filtered_entities)[:20]

    def _graph_retrieve(self, question: str, top_k: int = 3) -> List[Document]:
        """Truy vấn đồ thị để lấy chunks liên quan"""
        if not self.graph:
            return []

        keywords = self._extract_keywords(question)
        entities = self._extract_entities_from_question(question)

        related_chunks = set()

        for entity in entities:
            entity_id = f"entity_{entity.lower().replace(' ', '_')}"
            if self.graph.has_node(entity_id):
                neighbors = list(self.graph.neighbors(entity_id))
                related_chunks.update(neighbors)

        for node, data in self.graph.nodes(data=True):
            if data.get('type') == 'chunk':
                text = data.get('text', '').lower()
                if any(kw in text for kw in keywords):
                    related_chunks.add(node)

        expanded_chunks = set(related_chunks)
        for chunk_id in related_chunks:
            neighbors = list(self.graph.neighbors(chunk_id)) + list(self.graph.predecessors(chunk_id))
            expanded_chunks.update([n for n in neighbors if n.startswith('chunk_')])

        docs = []
        for chunk_id in list(expanded_chunks)[:top_k]:
            if self.graph.has_node(chunk_id):
                data = self.graph.nodes[chunk_id]
                doc = Document(
                    page_content=data.get('text', ''),
                    metadata=data.get('meta', {})
                )
                docs.append(doc)

        return docs

    def _extract_keywords(self, text: str) -> List[str]:
        """Trích xuất keywords từ text"""
        words = re.findall(r'\b\w+\b', text.lower())
        stop_words = {'là', 'có', 'được', 'trong', 'với', 'cho', 'của', 'và', 'hoặc', 'nhưng',
                     'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        keywords = [w for w in words if len(w) > 2 and w not in stop_words]
        return list(set(keywords))

    def _extract_entities_from_question(self, question: str) -> List[str]:
        """Trích xuất entities từ câu hỏi"""
        patterns = [
            r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',
            r'\b\d+(?:\.\d+)?(?:\s*(?:%|USD|VNĐ|đồng|triệu|tỷ))\b',
        ]

        entities = []
        for pattern in patterns:
            matches = re.findall(pattern, question)
            entities.extend(matches)

        return list(set(entities))

    def update_chunk_config(self, chunk_size: int, chunk_overlap: int) -> bool:
        """Cập nhật cấu hình chunk"""
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        print(f"✓ Graph RAG - Đã cập nhật chunk config: size={chunk_size}, overlap={chunk_overlap}")
        return True

    def get_chunk_config(self) -> Dict[str, int]:
        """Lấy cấu hình chunk hiện tại"""
        return {
            'chunk_size': self.chunk_size,
            'chunk_overlap': self.chunk_overlap
        }

    def process_document_with_config(self, file, file_name: str, chunk_size: int = None, chunk_overlap: int = None) -> bool:
        """Xử lý tài liệu với cấu hình chunk tùy chỉnh và xây dựng đồ thị"""
        use_chunk_size = chunk_size if chunk_size else self.chunk_size
        use_chunk_overlap = chunk_overlap if chunk_overlap else self.chunk_overlap

        tmp_path = None
        try:
            file_type = self._get_file_type(file_name)
            print(f"📄 Graph RAG - Đang xử lý {file_type.upper()}: {file_name}")
            print(f"⚙️ Chunk config: size={use_chunk_size}, overlap={use_chunk_overlap}")

            with tempfile.NamedTemporaryFile(delete=False, suffix=f'.{file_type}') as tmp_file:
                for chunk in file.chunks():
                    tmp_file.write(chunk)
                tmp_path = tmp_file.name

            documents = self._load_document(tmp_path, file_type)

            if not documents:
                raise ValueError(f"Không thể đọc nội dung từ {file_name}")

            print(f"✓ Đã đọc {len(documents)} {'trang' if file_type == 'pdf' else 'đoạn'}")

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=use_chunk_size,
                chunk_overlap=use_chunk_overlap,
                separators=["\n\n", "\n", ". ", " ", ""]
            )

            chunks = text_splitter.split_documents(documents)
            print(f"✓ Đã chia thành {len(chunks)} chunks")

            # Xây dựng đồ thị tri thức
            self._build_graph(chunks)

            # Vẫn giữ vector store để hybrid retrieval
            self.vector_store = FAISS.from_documents(chunks, self.embedding_model)

            self.retriever = self.vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 2}
            )

            prompt_template = """Bạn là trợ lý thông minh sử dụng Graph RAG, trả lời dựa trên đồ thị tri thức và ngữ cảnh được cung cấp.

YÊU CẦU RẤT QUAN TRỌNG:
- Trả lời đúng và trực tiếp vào câu hỏi
- Sử dụng thông tin từ đồ thị tri thức và ngữ cảnh để trả lời chính xác
- Độ dài: 3-5 câu (khoảng 100-150 từ), không được quá ngắn
- Viết mạch lạc, gần gũi như đang nói chuyện
- Nếu có thể, đề cập đến mối quan hệ giữa các khái niệm

Ngữ cảnh từ đồ thị tri thức:
{context}

Câu hỏi: {question}

Trả lời ngay (3-5 câu, sử dụng thông tin đồ thị): """

            prompt = PromptTemplate(
                template=prompt_template,
                input_variables=["context", "question"]
            )

            def format_docs(docs: List[Document]) -> str:
                if not docs:
                    return "Không có thông tin liên quan trong đồ thị tri thức."
                formatted = []
                for doc in docs[:3]:
                    content = doc.page_content[:400]
                    page_num = doc.metadata.get('page', '?')
                    formatted.append(f"[Trang {page_num}] {content}")
                return "\n\n".join(formatted)

            self.chain = (
                {
                    "context": self.retriever | RunnableLambda(format_docs),
                    "question": RunnablePassthrough()
                }
                | prompt
                | self.llm
                | StrOutputParser()
            )

            self.current_file_type = file_type
            self.current_file_name = file_name
            self.cache.clear()

            print(f"✓ Graph RAG - {file_type.upper()} đã xử lý xong ({len(chunks)} chunks, đồ thị: {len(self.graph.nodes)} nodes)")

            return True

        except Exception as e:
            print(f"✗ Lỗi Graph RAG xử lý {file_name}: {e}")
            return False
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def process_document(self, file, file_name: str) -> bool:
        """Xử lý tài liệu với cấu hình chunk hiện tại"""
        return self.process_document_with_config(file, file_name, self.chunk_size, self.chunk_overlap)

    def ask_question(self, question: str) -> Dict[str, Any]:
        """Trả lời câu hỏi sử dụng Graph RAG (hybrid retrieval)"""
        if not self.chain or not self.retriever or not self.graph:
            return {"answer": "⚠️ Vui lòng tải lên tài liệu và xử lý bằng Graph RAG trước.", "sources": []}

        cache_key = question.lower().strip()
        if cache_key in self.cache:
            if time.time() - self.cache_timestamp.get(cache_key, 0) > 1200:
                del self.cache[cache_key]
            else:
                return self.cache[cache_key]

        try:
            # Hybrid retrieval: vector + graph
            vector_docs = self.retriever.invoke(question)
            graph_docs = self._graph_retrieve(question, top_k=2)

            # Kết hợp và loại trùng lặp
            all_docs = []
            seen_texts = set()

            for doc in vector_docs + graph_docs:
                text = doc.page_content[:100]
                if text not in seen_texts:
                    all_docs.append(doc)
                    seen_texts.add(text)

            # Giới hạn số docs
            all_docs = all_docs[:4]

            # Tạo context từ hybrid docs
            context_parts = []
            for doc in all_docs:
                content = doc.page_content[:400]
                page_num = doc.metadata.get('page', '?')
                context_parts.append(f"[Trang {page_num}] {content}")
            context = "\n\n".join(context_parts)

            # Tạo prompt với context từ hybrid retrieval
            prompt_template = """Bạn là trợ lý thông minh sử dụng Graph RAG, trả lời dựa trên đồ thị tri thức và ngữ cảnh được cung cấp.

YÊU CẦU RẤT QUAN TRỌNG:
- Trả lời đúng và trực tiếp vào câu hỏi
- Sử dụng thông tin từ đồ thị tri thức và ngữ cảnh để trả lời chính xác
- Độ dài: 3-5 câu (khoảng 100-150 từ), không được quá ngắn
- Viết mạch lạc, gần gũi như đang nói chuyện
- Nếu có thể, đề cập đến mối quan hệ giữa các khái niệm

Ngữ cảnh từ đồ thị tri thức:
{context}

Câu hỏi: {question}

Trả lời ngay (3-5 câu, sử dụng thông tin đồ thị): """

            prompt = PromptTemplate(
                template=prompt_template,
                input_variables=["context", "question"]
            )

            chain = prompt | self.llm | StrOutputParser()
            answer = chain.invoke({"context": context, "question": question})

            if len(answer.split()) < 45:
                answer = self._lengthen_answer(answer, question)

            sources = []
            for doc in all_docs[:3]:
                page_number = doc.metadata.get('page_number', doc.metadata.get('page', '?'))
                file_type = doc.metadata.get('file_type', self.current_file_type or 'pdf')
                sources.append({
                    'content': doc.page_content[:180] + '...' if len(doc.page_content) > 180 else doc.page_content,
                    'page_number': page_number,
                    'file_type': file_type,
                    'metadata': doc.metadata
                })

            result = {"answer": answer, "sources": sources}

            self.cache[cache_key] = result
            self.cache_timestamp[cache_key] = time.time()

            return result

        except Exception as e:
            print(f"✗ Lỗi Graph RAG ask_question: {e}")
            return {"answer": "Có lỗi xảy ra khi xử lý câu hỏi bằng Graph RAG.", "sources": []}

    def _lengthen_answer(self, short_answer: str, question: str) -> str:
        """Thêm nội dung tự nhiên để đủ độ dài"""
        fillers = [
            " Ngoài ra, dựa trên đồ thị tri thức, ",
            " Theo mối quan hệ trong dữ liệu, ",
            " Từ phân tích đồ thị, có thể thấy rằng ",
            " Dựa trên các kết nối trong tài liệu, "
        ]
        return short_answer.strip() + random.choice(fillers)

    def get_document_info(self) -> Dict[str, Any]:
        """Lấy thông tin tài liệu hiện tại"""
        return {
            'file_name': self.current_file_name,
            'file_type': self.current_file_type,
            'has_vector_store': self.vector_store is not None,
            'has_graph': self.graph is not None,
            'graph_nodes': len(self.graph.nodes) if self.graph else 0,
            'graph_edges': len(self.graph.edges) if self.graph else 0
        }

    def clear(self):
        """Xóa dữ liệu hiện tại"""
        self.vector_store = None
        self.retriever = None
        self.chain = None
        self.graph = None
        self.cache.clear()
        self.current_file_type = None
        self.current_file_name = None
        print("✓ Graph RAG - Đã xóa dữ liệu")


# Instance toàn cục
graph_rag_service = GraphRAGService()
