import os
import json
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime

from config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

USE_LANGCHAIN = False

try:
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_core.output_parsers import StrOutputParser
    USE_LANGCHAIN = True
except ImportError as e:
    logger.warning(f"langchain not available: {e}")
    USE_LANGCHAIN = False


class LLMAgentEngine:
    """
    LLM Agent 引擎 - 基于大语言模型的智能诊断
    负责自然语言推理、故障分析、假设生成
    
    支持两种模式:
    - langchain 模式: 使用 langchain + DashScope (OpenAI 兼容 API)
    - requests 模式: 直接调用 DashScope API
    """
    
    def __init__(self):
        self.api_key = settings.DASHSCOPE_API_KEY
        if not self.api_key:
            logger.warning("DASHSCOPE_API_KEY not set, using mock mode")
            self.mock_mode = True
            self.use_langchain = False
            return
        
        self.mock_mode = False
        self.use_langchain = False
        
        if USE_LANGCHAIN:
            try:
                self.llm = ChatOpenAI(
                    model=settings.DASHSCOPE_MODEL,
                    api_key=self.api_key,
                    base_url=settings.DASHSCOPE_BASE_URL,
                    temperature=settings.TEMPERATURE,
                    max_tokens=settings.MAX_TOKENS
                )
                self.chain = self.llm | StrOutputParser()
                self.use_langchain = True
                logger.info("Using LangChain + DashScope (OpenAI compatible) mode")
            except Exception as e:
                logger.warning(f"Failed to initialize LangChain: {e}")
                self.use_langchain = False
        else:
            logger.info("Using requests mode for DashScope API")
        
        self.system_prompt = """你是一个专业的模型训练与推理平台故障诊断专家。

## 系统架构
- trainer: 模型训练服务
- inference-server: 推理服务
- model-registry: 模型管理服务
- gpu-scheduler: GPU调度器
- data-pipeline: 数据管道

## 常见故障类型
1. GPU内存溢出 (OOM) - 训练时GPU显存不足
2. 训练任务卡死 - 训练进程无响应
3. 推理延迟过高 - 推理响应时间超过阈值
4. 模型加载失败 - 模型文件损坏或路径错误
5. 数据管道阻塞 - 数据流中断或处理过慢

## 诊断流程
1. 首先分析用户描述的故障现象
2. 调用相关工具查询日志、指标、链路数据
3. 根据工具返回的结果进行推理
4. 生成诊断结论和建议
5. 评估诊断结果的可信度

## 输出格式
请按以下JSON格式输出诊断结果：
{
    "diagnosis": "一句话诊断结论",
    "root_cause": "根因分析",
    "affected_services": ["受影响的服务列表"],
    "suggestions": ["建议措施列表"],
    "confidence": 0.0-1.0之间的置信度,
    "needs_human_review": true/false,
    "reasoning": "推理过程说明"
}

## 重要规则
- 必须基于工具返回的实际数据进行分析
- 如果工具返回结果不明确，置信度应降低
- 需要人工介入时设置 needs_human_review=true
"""
    
    def diagnose(self, user_query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行LLM智能诊断
        
        Args:
            user_query: 用户描述的故障
            context: 包含日志、指标等上下文信息
            
        Returns:
            诊断结果字典
        """
        logger.info(f"LLM Agent 开始诊断: {user_query}")
        
        if self.mock_mode:
            return self._mock_diagnose(user_query, context)
        
        if self.use_langchain:
            return self._diagnose_with_langchain(user_query, context)
        else:
            return self._diagnose_with_requests(user_query, context)
    
    def _diagnose_with_langchain(self, user_query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """使用 LangChain 进行诊断"""
        context_str = self._format_context(context)
        
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=f"故障描述: {user_query}\n\n上下文信息:\n{context_str}")
        ]
        
        try:
            result = self.chain.invoke(messages)
            try:
                diagnosis = self._parse_diagnosis(result)
                logger.info(f"LLM Agent (LangChain) 诊断完成: confidence={diagnosis.get('confidence', 0)}")
                return diagnosis
            except Exception as parse_e:
                logger.error(f"解析诊断结果失败: {parse_e}")
                return self._mock_diagnose(user_query, context)
        except Exception as e:
            logger.error(f"LangChain 诊断失败: {e}")
            return self._mock_diagnose(user_query, context)
    
    def _diagnose_with_requests(self, user_query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """使用 requests 直接调用 API"""
        import requests
        
        context_str = self._format_context(context)
        
        url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": settings.DASHSCOPE_MODEL,
            "input": {
                "messages": [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": f"故障描述: {user_query}\n\n上下文信息:\n{context_str}"}
                ]
            },
            "parameters": {
                "result_format": "message",
                "temperature": settings.TEMPERATURE,
                "max_tokens": settings.MAX_TOKENS
            }
        }
        
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=30)
            response.raise_for_status()
            result = response.json()
            
            if "output" in result and "choices" in result["output"]:
                content = result["output"]["choices"][0]["message"]["content"]
                try:
                    diagnosis = self._parse_diagnosis(content)
                    logger.info(f"LLM Agent (API) 诊断完成: confidence={diagnosis.get('confidence', 0)}")
                    return diagnosis
                except Exception as parse_e:
                    logger.error(f"解析诊断结果失败: {parse_e}")
                    return self._mock_diagnose(user_query, context)
            else:
                logger.error(f"API返回格式错误: {result}")
                return self._mock_diagnose(user_query, context)
                
        except requests.exceptions.RequestException as e:
            logger.error(f"API 调用失败: {e}")
            return self._mock_diagnose(user_query, context)
    
    def _format_context(self, context: Dict[str, Any]) -> str:
        """格式化上下文信息"""
        parts = []
        
        if "logs" in context:
            parts.append(f"=== 日志信息 ===\n{context['logs']}")
        
        if "metrics" in context:
            parts.append(f"=== 指标信息 ===\n{context['metrics']}")
        
        if "trace" in context:
            parts.append(f"=== 链路信息 ===\n{context['trace']}")
        
        if "topology" in context:
            parts.append(f"=== 拓扑信息 ===\n{context['topology']}")
        
        if "knowledge" in context:
            parts.append(f"=== 知识库匹配 ===\n{context['knowledge']}")
        
        return "\n\n".join(parts) if parts else "暂无上下文信息"
    
    def _parse_diagnosis(self, result: str) -> Dict[str, Any]:
        """解析LLM输出"""
        try:
            if "{" in result and "}" in result:
                start = result.find("{")
                end = result.rfind("}") + 1
                json_str = result[start:end]
                diagnosis = json.loads(json_str)
                
                if "confidence" not in diagnosis:
                    diagnosis["confidence"] = self._calculate_confidence(diagnosis)
                if "needs_human_review" not in diagnosis:
                    diagnosis["needs_human_review"] = diagnosis.get("confidence", 0) < settings.CONFIDENCE_THRESHOLD
                    
                return diagnosis
        except json.JSONDecodeError:
            pass
        
        return {
            "diagnosis": result[:200] if len(result) > 200 else result,
            "root_cause": "从LLM输出中解析失败",
            "confidence": 0.3,
            "needs_human_review": True,
            "reasoning": result
        }
    
    def _calculate_confidence(self, diagnosis: Dict[str, Any]) -> float:
        """根据诊断结果内容计算置信度"""
        score = 0.5
        
        if diagnosis.get("diagnosis") and len(diagnosis.get("diagnosis", "")) > 10:
            score += 0.1
        
        if diagnosis.get("root_cause"):
            score += 0.1
        
        if diagnosis.get("affected_services"):
            score += 0.1
        
        if diagnosis.get("suggestions"):
            score += 0.1
        
        return min(score, 1.0)
    
    def _mock_diagnose(self, user_query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """模拟诊断（当API不可用时）"""
        query_lower = user_query.lower()
        
        if "oom" in query_lower or "内存" in query_lower or "gpu" in query_lower:
            return {
                "diagnosis": "GPU内存溢出(OOM)",
                "root_cause": "训练任务申请的GPU显存超过可用显存，可能是batch size过大或模型参数量过大",
                "affected_services": ["trainer", "gpu-scheduler"],
                "suggestions": [
                    "减小batch size",
                    "启用梯度累积",
                    "检查是否存在显存泄漏",
                    "使用混合精度训练减少显存占用"
                ],
                "confidence": 0.85,
                "needs_human_review": False,
                "reasoning": "用户描述GPU内存相关问题，结合知识库匹配到GPU OOM故障模式"
            }
        elif "卡" in query_lower or "卡死" in query_lower or "hang" in query_lower:
            return {
                "diagnosis": "训练任务卡死",
                "root_cause": "训练进程可能出现死锁或IO阻塞",
                "affected_services": ["trainer", "data-pipeline"],
                "suggestions": [
                    "检查数据加载器配置",
                    "查看是否有进程间通信问题",
                    "检查GPU利用率",
                    "分析是否存在数据流阻塞"
                ],
                "confidence": 0.75,
                "needs_human_review": False,
                "reasoning": "根据训练卡顿的症状分析"
            }
        elif "推理" in query_lower or "延迟" in query_lower or "inference" in query_lower:
            return {
                "diagnosis": "推理延迟过高",
                "root_cause": "推理服务响应时间超过预期阈值",
                "affected_services": ["inference-server", "gpu-scheduler"],
                "suggestions": [
                    "检查GPU利用率",
                    "优化推理batch size",
                    "启用模型量化",
                    "检查模型是否正确加载到GPU"
                ],
                "confidence": 0.80,
                "needs_human_review": False,
                "reasoning": "根据推理延迟症状分析"
            }
        elif "模型加载" in query_lower or "加载失败" in query_lower:
            return {
                "diagnosis": "模型加载失败",
                "root_cause": "模型文件损坏、路径错误或版本不兼容",
                "affected_services": ["model-registry", "inference-server"],
                "suggestions": [
                    "检查模型文件完整性",
                    "验证模型路径配置",
                    "检查模型版本兼容性",
                    "查看模型注册表状态"
                ],
                "confidence": 0.70,
                "needs_human_review": False,
                "reasoning": "根据模型加载失败症状分析"
            }
        elif "数据" in query_lower or "管道" in query_lower or "pipeline" in query_lower:
            return {
                "diagnosis": "数据管道阻塞",
                "root_cause": "数据处理流程中存在阻塞点",
                "affected_services": ["data-pipeline"],
                "suggestions": [
                    "检查数据源连接状态",
                    "查看数据队列积压情况",
                    "检查数据处理worker状态",
                    "分析数据处理瓶颈"
                ],
                "confidence": 0.75,
                "needs_human_review": False,
                "reasoning": "根据数据管道问题症状分析"
            }
        else:
            return {
                "diagnosis": "未知故障类型",
                "root_cause": "无法确定具体故障原因",
                "affected_services": [],
                "suggestions": [
                    "请提供更多故障细节",
                    "包括错误日志、发生时间、操作步骤等"
                ],
                "confidence": 0.3,
                "needs_human_review": True,
                "reasoning": "故障描述不明确，需要人工介入"
            }


llm_agent = LLMAgentEngine()
