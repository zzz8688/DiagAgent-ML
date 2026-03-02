import json
import logging
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from enum import Enum

from config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ConfidenceLevel(Enum):
    """置信度等级"""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    VERY_LOW = "very_low"


@dataclass
class UncertaintyAssessment:
    """不确定性评估结果"""
    confidence_score: float
    confidence_level: ConfidenceLevel
    factors: List[str]
    recommendations: List[str]
    needs_routing: bool
    routing_target: Optional[str] = None


class UncertaintyQuantifier:
    """
    不确定性量化模块
    评估LLM输出结果的置信度，并决定是否需要人工介入
    """
    
    def __init__(self, threshold: float = None):
        self.threshold = threshold or settings.CONFIDENCE_THRESHOLD
    
    def assess(self, diagnosis: Dict[str, Any], context: Dict[str, Any]) -> UncertaintyAssessment:
        """
        评估诊断结果的不确定性
        
        Args:
            diagnosis: LLM或Orchestrator的诊断结果
            context: 诊断上下文信息
            
        Returns:
            不确定性评估结果
        """
        logger.info(f"开始不确定性评估，阈值: {self.threshold}")
        
        factors = []
        confidence = diagnosis.get("confidence", 0.5)
        
        if confidence < self.threshold:
            factors.append(f"置信度低于阈值 ({confidence:.2f} < {self.threshold})")
        
        if not diagnosis.get("root_cause"):
            factors.append("缺少根因分析")
            confidence -= 0.15
        
        if not diagnosis.get("suggestions"):
            factors.append("缺少处理建议")
            confidence -= 0.1
        
        if not diagnosis.get("affected_services"):
            factors.append("未确定受影响服务")
            confidence -= 0.1
        
        reasoning = diagnosis.get("reasoning", "")
        if not reasoning or len(reasoning) < 20:
            factors.append("推理过程不充分")
            confidence -= 0.1
        
        if context.get("logs_missing"):
            factors.append("日志信息缺失")
            confidence -= 0.15
        
        if context.get("metrics_missing"):
            factors.append("指标信息缺失")
            confidence -= 0.1
        
        if context.get("verification_failed"):
            factors.append("假设验证未通过")
            confidence -= 0.2
        
        confidence = max(0.0, min(confidence, 1.0))
        
        confidence_level = self._get_confidence_level(confidence)
        needs_routing = confidence < self.threshold
        
        recommendations = self._generate_recommendations(factors, confidence_level)
        routing_target = self._determine_routing_target(diagnosis) if needs_routing else None
        
        assessment = UncertaintyAssessment(
            confidence_score=confidence,
            confidence_level=confidence_level,
            factors=factors,
            recommendations=recommendations,
            needs_routing=needs_routing,
            routing_target=routing_target
        )
        
        logger.info(f"不确定性评估完成: confidence={confidence:.2f}, level={confidence_level.value}, needs_routing={needs_routing}")
        
        return assessment
    
    def _get_confidence_level(self, confidence: float) -> ConfidenceLevel:
        """获取置信度等级"""
        if confidence >= 0.85:
            return ConfidenceLevel.HIGH
        elif confidence >= 0.7:
            return ConfidenceLevel.MEDIUM
        elif confidence >= 0.5:
            return ConfidenceLevel.LOW
        else:
            return ConfidenceLevel.VERY_LOW
    
    def _generate_recommendations(self, factors: List[str], level: ConfidenceLevel) -> List[str]:
        """生成建议"""
        recommendations = []
        
        if level == ConfidenceLevel.VERY_LOW:
            recommendations.append("强烈建议人工介入处理")
            recommendations.append("系统无法给出可靠诊断结论")
        elif level == ConfidenceLevel.LOW:
            recommendations.append("建议人工复核诊断结果")
            recommendations.append("可作为初步参考但需专家确认")
        
        if "日志信息缺失" in factors:
            recommendations.append("补充日志信息可提高诊断准确度")
        
        if "指标信息缺失" in factors:
            recommendations.append("补充指标信息可提高诊断准确度")
        
        if "假设验证未通过" in factors:
            recommendations.append("需要通过工具验证假设")
        
        if not recommendations:
            recommendations.append("诊断结果置信度较高，可按建议执行")
        
        return recommendations
    
    def _determine_routing_target(self, diagnosis: Dict[str, Any]) -> str:
        """确定路由目标专家"""
        affected_services = diagnosis.get("affected_services", [])
        diagnosis_text = diagnosis.get("diagnosis", "").lower()
        
        service_expert_map = {
            "trainer": "模型训练专家",
            "gpu-scheduler": "GPU调度专家",
            "gpu": "GPU调度专家",
            "inference-server": "推理服务专家",
            "inference": "推理服务专家",
            "model-registry": "模型管理专家",
            "model": "模型管理专家",
            "data-pipeline": "数据管道专家",
            "data": "数据管道专家"
        }
        
        for service in affected_services:
            if service in service_expert_map:
                return service_expert_map[service]
        
        for key, expert in service_expert_map.items():
            if key in diagnosis_text:
                return expert
        
        return "值班SRE工程师"
    
    def should_route(self, diagnosis: Dict[str, Any], context: Dict[str, Any]) -> tuple[bool, Optional[str]]:
        """
        判断是否需要路由
        
        Returns:
            (是否需要路由, 路由目标)
        """
        assessment = self.assess(diagnosis, context)
        return assessment.needs_routing, assessment.routing_target


class SmartRouter:
    """
    智能路由模块
    基于不确定性评估结果，将问题路由给相应的专家
    """
    
    def __init__(self, quantifier: UncertaintyQuantifier = None):
        self.quantifier = quantifier or UncertaintyQuantifier()
        self.expert_pool = self._init_expert_pool()
    
    def _init_expert_pool(self) -> Dict[str, Dict[str, Any]]:
        """初始化专家池"""
        return {
            "GPU调度专家": {
                "domain": "GPU资源调度",
                "skills": ["CUDA", "GPU监控", "资源分配", "OOM处理"],
                "services": ["gpu-scheduler", "trainer"]
            },
            "模型训练专家": {
                "domain": "模型训练",
                "skills": ["PyTorch", "TensorFlow", "分布式训练", "梯度优化"],
                "services": ["trainer"]
            },
            "推理服务专家": {
                "domain": "推理服务",
                "skills": ["模型部署", "推理优化", "延迟优化", "批处理"],
                "services": ["inference-server"]
            },
            "模型管理专家": {
                "domain": "模型管理",
                "skills": ["模型存储", "模型版本", "模型加载", "模型转换"],
                "services": ["model-registry"]
            },
            "数据管道专家": {
                "domain": "数据管道",
                "skills": ["数据流", "ETL", "数据清洗", "数据同步"],
                "services": ["data-pipeline"]
            },
            "值班SRE工程师": {
                "domain": "通用运维",
                "skills": ["故障排查", "日志分析", "监控告警", "应急响应"],
                "services": []
            }
        }
    
    def route(self, diagnosis: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行智能路由
        
        Returns:
            路由结果
        """
        logger.info("执行智能路由")
        
        assessment = self.quantifier.assess(diagnosis, context)
        
        if not assessment.needs_routing:
            return {
                "routed": False,
                "message": "诊断结果置信度足够，无需人工介入",
                "expert": None,
                "confidence": assessment.confidence_score
            }
        
        target_expert = assessment.routing_target or "值班SRE工程师"
        
        routing_context = self._build_routing_context(diagnosis, context)
        
        expert_info = self.expert_pool.get(target_expert, self.expert_pool["值班SRE工程师"])
        
        result = {
            "routed": True,
            "message": f"系统置信度不足({assessment.confidence_score:.2f})，自动路由给{target_expert}",
            "expert": target_expert,
            "expert_domain": expert_info["domain"],
            "confidence": assessment.confidence_score,
            "factors": assessment.factors,
            "routing_context": routing_context,
            "recommendations": assessment.recommendations
        }
        
        logger.info(f"路由完成: {target_expert}")
        
        return result
    
    def _build_routing_context(self, diagnosis: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """构建路由上下文"""
        return {
            "original_query": context.get("original_query", ""),
            "diagnosis": diagnosis.get("diagnosis"),
            "root_cause": diagnosis.get("root_cause"),
            "affected_services": diagnosis.get("affected_services", []),
            "findings": context.get("findings", {}),
            "error_patterns": context.get("error_patterns", []),
            "partial_conclusions": {
                "diagnosis": diagnosis.get("diagnosis"),
                "confidence": diagnosis.get("confidence"),
                "reasoning": diagnosis.get("reasoning", "")[:500]
            }
        }
    
    def get_available_experts(self) -> List[Dict[str, Any]]:
        """获取可用专家列表"""
        return [
            {
                "name": name,
                "domain": info["domain"],
                "skills": info["skills"],
                "services": info["services"]
            }
            for name, info in self.expert_pool.items()
        ]


uncertainty_quantifier = UncertaintyQuantifier()
smart_router = SmartRouter()
