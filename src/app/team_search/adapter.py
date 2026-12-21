"""Convert colleague's Source records into the calculator's Retrieval/Hit."""
from pathlib import Path
from app.data.parse import Fragment
from app.data.index import Hit
from app.data.retriever import Retrieval
from app.data.index import content_terms
from .search import search_manuals, fragments_by_work

def adapt(query, sources):
    hits=[Hit(fragment=Fragment(text=item.text,source=Path(item.source_file).stem,
         page=item.page,work=item.work),score=0,dense_score=item.similarity) for item in sources]
    return Retrieval(query=query,hits=hits,relevant=bool(hits),
                     dense_score=max((hit.dense_score for hit in hits),default=0))

class TeamRetriever:
    def search_work(self, query, work, top_k):
        """При заданном номере ищем внутри работы, не по всем книгам."""
        ranked = search_manuals(query, work=work, k=max(15, top_k * 3))
        similarity = {item.chunk_id: item.similarity for item in ranked}
        terms = content_terms(query)
        candidates = []
        for item in fragments_by_work(work, None):
            # Вопросы для самопроверки не должны становиться ответами Консультанта.
            if "КОНТРОЛЬНЫЕ ВОПРОСЫ" in " ".join(item.text.upper().split()) or item.text.count("?") >= 2:
                continue
            item.similarity = similarity.get(item.chunk_id, 0)
            overlap = len(terms & content_terms(item.text))
            if overlap or item.similarity:
                candidates.append((overlap, item.similarity, item))
        candidates.sort(key=lambda row: row[:2], reverse=True)
        return adapt(query, [row[2] for row in candidates[:top_k]])

    def fragments_for(self,work_or_topic,limit=5,work="",kind="text"):
        if kind!="text":
            raise ValueError("Поисковик команды пока предоставляет текстовые фрагменты, не отдельный банк вопросов")
        if work:
            # Formula selection must see the whole selected lab, including later pages.
            return adapt(work_or_topic,fragments_by_work(work,None))
        return self.search(work_or_topic,limit,kind)

    def search(self,query,top_k=5,kind="text"):
        if kind not in ("text",None):
            raise ValueError("Поддержан поиск текстовых фрагментов")
        sources=search_manuals(query,k=max(15,top_k*3))
        terms=content_terms(query)
        # Keep the colleague's neural candidates, then prefer literal matches
        # to Russian query terms. Synonym-only results retain their vector order.
        if terms:
            sources.sort(key=lambda item:(len(terms & content_terms(item.text))/len(terms),item.similarity),reverse=True)
        return adapt(query,sources[:top_k])
