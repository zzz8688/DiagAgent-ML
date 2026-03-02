from fastapi import APIRouter
from typing import List, Dict, Any, Optional
import logging

from engine import DiagnosticTools

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter()

tools = DiagnosticTools()


@router.get("/logs")
async def query_logs(query: str = ""):
    """
    查询日志
    
    Args:
        query: 搜索关键词
    """
    logger.info(f"查询日志: {query}")
    result = tools.query_logs(query)
    
    return {
        "query": query,
        "result": result
    }


@router.get("/metrics")
async def query_metrics(services: str = ""):
    """
    查询指标
    
    Args:
        services: 服务名称，多个用逗号分隔
    """
    service_list = services.split(",") if services else []
    logger.info(f"查询指标: {service_list}")
    
    result = tools.query_metrics(service_list)
    
    return {
        "services": service_list,
        "result": result
    }


@router.get("/trace")
async def query_trace(trace_id: str):
    """
    查询链路追踪
    
    Args:
        trace_id: 链路追踪ID
    """
    logger.info(f"查询链路: {trace_id}")
    
    result = tools.query_trace(trace_id)
    
    return {
        "trace_id": trace_id,
        "result": result
    }


@router.get("/topology")
async def query_topology(services: str = ""):
    """
    查询服务拓扑
    
    Args:
        services: 服务名称，多个用逗号分隔
    """
    service_list = services.split(",") if services else []
    logger.info(f"查询拓扑: {service_list}")
    
    result = tools.query_topology(service_list)
    
    return {
        "services": service_list,
        "result": result
    }


@router.get("/knowledge")
async def query_knowledge(query: str):
    """
    查询知识库
    
    Args:
        query: 搜索关键词
    """
    logger.info(f"查询知识库: {query}")
    
    result = tools.query_knowledge(query)
    
    return {
        "query": query,
        "result": result
    }


@router.get("/services")
async def get_services():
    """获取所有服务"""
    return {
        "services": [
            {"name": "trainer", "description": "模型训练服务"},
            {"name": "inference-server", "description": "推理服务"},
            {"name": "model-registry", "description": "模型管理服务"},
            {"name": "gpu-scheduler", "description": "GPU调度器"},
            {"name": "data-pipeline", "description": "数据管道"}
        ]
    }
