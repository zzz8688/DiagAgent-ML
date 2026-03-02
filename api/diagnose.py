from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import logging

from engine import llm_agent, get_orchestrator
from uncertainty import smart_router, uncertainty_quantifier
from knowledge import knowledge_base

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter()


class DiagnoseRequest(BaseModel):
    query: str
    use_llm: bool = True
    use_orchestrator: bool = True


class DiagnoseResponse(BaseModel):
    success: bool
    diagnosis: str
    root_cause: str
    affected_services: List[str]
    suggestions: List[str]
    confidence: float
    needs_human_review: bool
    reasoning: str
    engine: str
    findings: Dict[str, Any] = {}
    verification_results: List[str] = []
    routing_info: Optional[Dict[str, Any]] = None


@router.post("/diagnose", response_model=DiagnoseResponse)
async def diagnose(request: DiagnoseRequest):
    """
    执行故障诊断
    
    支持两种引擎:
    - LLM Agent: 基于大语言模型的智能诊断
    - Orchestrator: 确定性流程编排
    
    自动进行不确定性评估和智能路由
    """
    logger.info(f"收到诊断请求: {request.query}")
    
    llm_result = None
    orchestrator_result = None
    
    if request.use_llm:
        logger.info("调用 LLM Agent 引擎")
        context = _build_context(request.query)
        llm_result = llm_agent.diagnose(request.query, context)
        logger.info(f"LLM Agent 结果: confidence={llm_result.get('confidence', 0)}")
    
    if request.use_orchestrator:
        logger.info("调用 Orchestrator 引擎")
        orch = get_orchestrator()
        orchestrator_result = orch.diagnose(request.query)
    
    final_result = _merge_results(llm_result, orchestrator_result)
    
    context = {
        "original_query": request.query,
        "findings": final_result.get("findings", {}),
        "error_patterns": final_result.get("error_patterns", [])
    }
    
    assessment = uncertainty_quantifier.assess(final_result, context)
    
    if assessment.needs_routing:
        routing_info = smart_router.route(final_result, context)
        final_result["needs_human_review"] = True
        final_result["routing_info"] = routing_info
    else:
        final_result["needs_human_review"] = False
        final_result["routing_info"] = None
    
    return DiagnoseResponse(
        success=final_result.get("success", True),
        diagnosis=final_result.get("diagnosis", ""),
        root_cause=final_result.get("root_cause", ""),
        affected_services=final_result.get("affected_services", []),
        suggestions=final_result.get("suggestions", []),
        confidence=final_result.get("confidence", 0.0),
        needs_human_review=final_result.get("needs_human_review", False),
        reasoning=final_result.get("reasoning", ""),
        engine="LLM + Orchestrator",
        findings=final_result.get("findings", {}),
        verification_results=final_result.get("verification_results", []),
        routing_info=final_result.get("routing_info")
    )


@router.post("/diagnose/llm")
async def diagnose_with_llm(request: DiagnoseRequest):
    """仅使用 LLM Agent 进行诊断"""
    logger.info(f"LLM 诊断请求: {request.query}")
    
    context = _build_context(request.query)
    result = llm_agent.diagnose(request.query, context)
    
    assessment = uncertainty_quantifier.assess(result, context)
    
    return {
        "success": True,
        "engine": "LLM Agent",
        "diagnosis": result,
        "uncertainty_assessment": {
            "confidence_score": assessment.confidence_score,
            "confidence_level": assessment.confidence_level.value,
            "factors": assessment.factors,
            "recommendations": assessment.recommendations,
            "needs_routing": assessment.needs_routing
        }
    }


@router.post("/diagnose/orchestrator")
async def diagnose_with_orchestrator(request: DiagnoseRequest):
    """仅使用 Orchestrator 进行诊断"""
    logger.info(f"Orchestrator 诊断请求: {request.query}")
    
    orch = get_orchestrator()
    result = orch.diagnose(request.query)
    
    return {
        "success": result.success,
        "engine": "Orchestrator",
        "diagnosis": {
            "diagnosis": result.diagnosis,
            "root_cause": result.root_cause,
            "affected_services": result.affected_services,
            "suggestions": result.suggestions,
            "confidence": result.confidence,
            "reasoning": result.reasoning,
            "findings": result.findings,
            "verification_results": result.verification_results
        }
    }


@router.get("/experts")
async def get_experts():
    """获取可用的专家列表"""
    experts = smart_router.get_available_experts()
    return {"experts": experts}


@router.post("/route")
async def manual_route(diagnosis: Dict[str, Any], context: Dict[str, Any]):
    """手动触发路由"""
    routing_result = smart_router.route(diagnosis, context)
    return routing_result


def _build_context(query: str) -> Dict[str, Any]:
    """构建诊断上下文"""
    tools = get_orchestrator().tools
    
    log_result = tools.query_logs(query)
    error_patterns = _extract_patterns(log_result)
    
    services = _infer_services(error_patterns)
    metrics_result = tools.query_metrics(services)
    topology_result = tools.query_topology(services)
    knowledge_result = tools.query_knowledge(query)
    
    return {
        "logs": log_result,
        "metrics": metrics_result,
        "topology": topology_result,
        "knowledge": knowledge_result,
        "error_patterns": error_patterns,
        "services": services
    }


def _extract_patterns(log_text: str) -> List[str]:
    """提取错误模式"""
    patterns = []
    text_lower = log_text.lower()
    
    if "oom" in text_lower or "out of memory" in text_lower:
        patterns.append("GPU OOM")
    if "timeout" in text_lower:
        patterns.append("TIMEOUT")
    if "hang" in text_lower or "卡" in text_lower:
        patterns.append("HANG")
    if "load" in text_lower and "fail" in text_lower:
        patterns.append("LOAD FAIL")
    if "deadlock" in text_lower:
        patterns.append("DEADLOCK")
    if "gpu" in text_lower or "cuda" in text_lower:
        patterns.append("GPU ERROR")
    
    return patterns


def _infer_services(patterns: List[str]) -> List[str]:
    """从错误模式推断服务"""
    services = []
    
    for pattern in patterns:
        if "OOM" in pattern or "GPU" in pattern:
            services.extend(["trainer", "gpu-scheduler"])
        elif "TIMEOUT" in pattern:
            services.extend(["inference-server", "data-pipeline"])
        elif "LOAD" in pattern:
            services.extend(["model-registry", "inference-server"])
        elif "HANG" in pattern:
            services.extend(["trainer", "data-pipeline"])
    
    return list(set(services)) if services else ["trainer"]


def _merge_results(llm_result: Optional[Dict], orch_result: Optional[Any]) -> Dict[str, Any]:
    """合并LLM和Orchestrator的结果"""
    if llm_result and orch_result:
        if orch_result.success:
            return {
                "success": True,
                "diagnosis": orch_result.diagnosis,
                "root_cause": orch_result.root_cause,
                "affected_services": orch_result.affected_services,
                "suggestions": orch_result.suggestions,
                "confidence": (llm_result.get("confidence", 0) + orch_result.confidence) / 2,
                "reasoning": f"LLM: {llm_result.get('reasoning', '')}\nOrchestrator: {orch_result.reasoning}",
                "findings": orch_result.findings,
                "verification_results": orch_result.verification_results,
                "error_patterns": []
            }
    
    if llm_result:
        return {
            "success": True,
            "diagnosis": llm_result.get("diagnosis", ""),
            "root_cause": llm_result.get("root_cause", ""),
            "affected_services": llm_result.get("affected_services", []),
            "suggestions": llm_result.get("suggestions", []),
            "confidence": llm_result.get("confidence", 0.5),
            "reasoning": llm_result.get("reasoning", ""),
            "findings": {},
            "verification_results": [],
            "error_patterns": []
        }
    
    if orch_result:
        return {
            "success": orch_result.success,
            "diagnosis": orch_result.diagnosis,
            "root_cause": orch_result.root_cause,
            "affected_services": orch_result.affected_services,
            "suggestions": orch_result.suggestions,
            "confidence": orch_result.confidence,
            "reasoning": orch_result.reasoning,
            "findings": orch_result.findings,
            "verification_results": orch_result.verification_results,
            "error_patterns": []
        }
    
    return {
        "success": False,
        "diagnosis": "诊断失败",
        "root_cause": "无法获取诊断结果",
        "affected_services": [],
        "suggestions": [],
        "confidence": 0.0,
        "reasoning": "",
        "findings": {},
        "verification_results": [],
        "error_patterns": []
    }
