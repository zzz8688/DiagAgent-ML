from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from datetime import datetime
import logging

from knowledge import knowledge_base, KnowledgeEntry

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter()


class KnowledgeRequest(BaseModel):
    title: str
    content: str
    category: str
    tags: List[str]
    related_services: List[str]


class KnowledgeResponse(BaseModel):
    id: str
    title: str
    content: str
    category: str
    tags: List[str]
    related_services: List[str]
    created_at: str
    updated_at: str


@router.get("/search")
async def search_knowledge(query: str, top_k: int = 3):
    """
    搜索知识库
    
    Args:
        query: 搜索关键词
        top_k: 返回前k条结果
    """
    logger.info(f"知识库搜索: {query}")
    
    results = knowledge_base.search(query, top_k)
    
    return {
        "query": query,
        "count": len(results),
        "results": [
            {
                "id": entry.id,
                "title": entry.title,
                "content": entry.content[:500] + "..." if len(entry.content) > 500 else entry.content,
                "category": entry.category,
                "tags": entry.tags,
                "related_services": entry.related_services,
                "score": "high" if results.index(entry) == 0 else "medium"
            }
            for entry in results
        ]
    }


@router.get("/category/{category}")
async def get_by_category(category: str):
    """按类别获取知识"""
    results = knowledge_base.get_by_category(category)
    
    return {
        "category": category,
        "count": len(results),
        "results": [_entry_to_dict(e) for e in results]
    }


@router.get("/service/{service}")
async def get_by_service(service: str):
    """按服务获取知识"""
    results = knowledge_base.get_by_service(service)
    
    return {
        "service": service,
        "count": len(results),
        "results": [_entry_to_dict(e) for e in results]
    }


@router.get("/all")
async def get_all_knowledge():
    """获取所有知识"""
    entries = knowledge_base.get_all()
    
    return {
        "count": len(entries),
        "results": [_entry_to_dict(e) for e in entries]
    }


@router.get("/{entry_id}")
async def get_knowledge(entry_id: str):
    """获取指定知识条目"""
    entry = knowledge_base.entries.get(entry_id)
    
    if not entry:
        raise HTTPException(status_code=404, detail="知识条目不存在")
    
    return _entry_to_dict(entry)


@router.post("/add")
async def add_knowledge(request: KnowledgeRequest):
    """添加新知识条目"""
    entry_id = f"KB-{len(knowledge_base.entries) + 1:03d}"
    
    entry = KnowledgeEntry(
        id=entry_id,
        title=request.title,
        content=request.content,
        category=request.category,
        tags=request.tags,
        related_services=request.related_services,
        created_at=datetime.now().isoformat(),
        updated_at=datetime.now().isoformat()
    )
    
    knowledge_base.add_entry(entry)
    
    return {
        "success": True,
        "id": entry_id,
        "message": f"知识条目 {entry_id} 添加成功"
    }


@router.put("/{entry_id}")
async def update_knowledge(entry_id: str, request: KnowledgeRequest):
    """更新知识条目"""
    if entry_id not in knowledge_base.entries:
        raise HTTPException(status_code=404, detail="知识条目不存在")
    
    entry = knowledge_base.entries[entry_id]
    entry.title = request.title
    entry.content = request.content
    entry.category = request.category
    entry.tags = request.tags
    entry.related_services = request.related_services
    entry.updated_at = datetime.now().isoformat()
    
    return {
        "success": True,
        "message": f"知识条目 {entry_id} 更新成功"
    }


@router.delete("/{entry_id}")
async def delete_knowledge(entry_id: str):
    """删除知识条目"""
    if entry_id not in knowledge_base.entries:
        raise HTTPException(status_code=404, detail="知识条目不存在")
    
    del knowledge_base.entries[entry_id]
    
    return {
        "success": True,
        "message": f"知识条目 {entry_id} 删除成功"
    }


def _entry_to_dict(entry: KnowledgeEntry) -> Dict[str, Any]:
    return {
        "id": entry.id,
        "title": entry.title,
        "content": entry.content,
        "category": entry.category,
        "tags": entry.tags,
        "related_services": entry.related_services,
        "created_at": entry.created_at,
        "updated_at": entry.updated_at
    }
