import os
import json
import logging
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
from datetime import datetime

from config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class DiagnosticContext:
    """诊断上下文"""
    original_query: str = ""
    logs: str = ""
    metrics: str = ""
    trace: str = ""
    topology: str = ""
    knowledge: str = ""
    error_patterns: List[str] = field(default_factory=list)
    affected_services: List[str] = field(default_factory=list)
    findings: Dict[str, Any] = field(default_factory=dict)
    confidence_score: float = 0.0
    verified: bool = False
    verification_results: List[str] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class StepResult:
    """步骤执行结果"""
    success: bool
    message: str
    data: Any = None
    error_patterns: List[str] = field(default_factory=list)
    trace_id: Optional[str] = None
    affected_services: List[str] = field(default_factory=list)


@dataclass
class DiagnosticResult:
    """诊断结果"""
    success: bool
    diagnosis: str
    root_cause: str
    affected_services: List[str]
    suggestions: List[str]
    confidence: float
    needs_human_review: bool
    reasoning: str
    findings: Dict[str, Any] = field(default_factory=dict)
    verification_results: List[str] = field(default_factory=list)
    routing_target: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class OrchestratorEngine:
    """
    Orchestrator 引擎 - 确定性流程编排
    负责按步骤执行诊断流程，整合各工具结果
    """
    
    def __init__(self, tools: 'DiagnosticTools'):
        self.tools = tools
        self.confidence_threshold = settings.CONFIDENCE_THRESHOLD
        self.max_verification_iterations = settings.MAX_VERIFICATION_ITERATIONS
    
    def diagnose(self, user_query: str) -> DiagnosticResult:
        """
        执行确定性流程编排诊断
        
        Args:
            user_query: 用户描述的故障
            
        Returns:
            诊断结果
        """
        logger.info(f"Orchestrator 开始诊断: {user_query}")
        
        context = DiagnosticContext()
        context.original_query = user_query
        
        step1_logs = self._step1_log_analysis(user_query, context)
        if not step1_logs.success:
            return self._create_failure_result("日志分析失败，无法获取有效线索")
        
        context.logs = step1_logs.data or ""
        context.error_patterns = step1_logs.error_patterns
        context.findings["logs"] = context.logs
        
        step2_metrics = self._step2_metrics_analysis(context.error_patterns, context)
        if step2_metrics.success:
            context.metrics = step2_metrics.data or ""
            context.findings["metrics"] = context.metrics
        
        step3_trace = self._step3_trace_analysis(step1_logs.trace_id, context)
        if step3_trace.success:
            context.trace = step3_trace.data or ""
            context.findings["trace"] = context.trace
        
        step4_topology = self._step4_topology_analysis(step3_trace.affected_services, context)
        if step4_topology.success:
            context.topology = step4_topology.data or ""
            context.findings["topology"] = context.topology
        
        step5_knowledge = self._step5_knowledge_match(context.error_patterns, context)
        if step5_knowledge.success:
            context.knowledge = step5_knowledge.data or ""
            context.findings["knowledge"] = context.knowledge
        
        confidence = self._calculate_confidence(context)
        context.confidence_score = confidence
        
        verified = self._verify_hypothesis(context)
        context.verified = verified
        
        if confidence >= self.confidence_threshold and verified:
            return self._create_success_result(context)
        else:
            routing_reason = f"置信度 {confidence:.2f} < {self.confidence_threshold} 或验证未通过"
            return self._create_routing_result(context, routing_reason)
    
    def _step1_log_analysis(self, query: str, context: DiagnosticContext) -> StepResult:
        """步骤1: 日志分析"""
        logger.info("步骤1: 日志分析")
        
        log_result = self.tools.query_logs(query)
        
        if "未找到" in log_result or "无结果" in log_result:
            log_result = self.tools.query_logs("GPU OOM error")
            if "未找到" in log_result:
                return StepResult(False, "日志搜索无结果")
        
        error_patterns = self._extract_error_patterns(log_result)
        trace_id = self._extract_trace_id(log_result)
        
        context.error_patterns = error_patterns
        
        return StepResult(
            success=True,
            message="日志分析完成",
            data=log_result,
            error_patterns=error_patterns,
            trace_id=trace_id
        )
    
    def _step2_metrics_analysis(self, error_patterns: List[str], context: DiagnosticContext) -> StepResult:
        """步骤2: 指标分析"""
        logger.info("步骤2: 指标分析")
        
        services = self._infer_services_from_patterns(error_patterns)
        
        metrics_result = self.tools.query_metrics(services)
        
        return StepResult(
            success=True,
            message="指标分析完成",
            data=metrics_result,
            affected_services=services
        )
    
    def _step3_trace_analysis(self, trace_id: Optional[str], context: DiagnosticContext) -> StepResult:
        """步骤3: 链路追踪"""
        logger.info(f"步骤3: 链路追踪, trace_id={trace_id}")
        
        if not trace_id:
            trace_id = self._generate_mock_trace_id(context.error_patterns)
        
        trace_result = self.tools.query_trace(trace_id)
        affected_services = self._extract_services_from_trace(trace_result)
        
        context.affected_services = affected_services
        
        return StepResult(
            success=True,
            message="链路追踪完成",
            data=trace_result,
            trace_id=trace_id,
            affected_services=affected_services
        )
    
    def _step4_topology_analysis(self, services: List[str], context: DiagnosticContext) -> StepResult:
        """步骤4: 拓扑分析"""
        logger.info(f"步骤4: 拓扑分析, services={services}")
        
        if not services:
            services = ["trainer", "inference-server", "model-registry"]
        
        topology_result = self.tools.query_topology(services)
        
        return StepResult(
            success=True,
            message="拓扑分析完成",
            data=topology_result,
            affected_services=services
        )
    
    def _step5_knowledge_match(self, error_patterns: List[str], context: DiagnosticContext) -> StepResult:
        """步骤5: 知识库匹配"""
        logger.info("步骤5: 知识库匹配")
        
        search_query = " ".join(error_patterns) if error_patterns else context.original_query
        knowledge_result = self.tools.query_knowledge(search_query)
        
        return StepResult(
            success=True,
            message="知识库匹配完成",
            data=knowledge_result
        )
    
    def _calculate_confidence(self, context: DiagnosticContext) -> float:
        """计算置信度"""
        score = 0.3
        
        if context.logs:
            score += 0.2
        
        if context.metrics:
            score += 0.1
        
        if context.trace:
            score += 0.1
        
        if context.topology:
            score += 0.1
        
        if context.knowledge:
            score += 0.1
        
        if context.error_patterns:
            score += 0.1
        
        return min(score, 1.0)
    
    def _verify_hypothesis(self, context: DiagnosticContext) -> bool:
        """验证假设"""
        logger.info("执行假设验证")
        
        verification_results = []
        
        if "OOM" in context.error_patterns or "memory" in str(context.error_patterns).lower():
            if "GPU" in context.metrics or "memory" in context.metrics.lower():
                verification_results.append("GPU内存异常已验证")
                return True
        
        if "timeout" in str(context.error_patterns).lower():
            if "latency" in context.metrics.lower() or "delay" in context.metrics.lower():
                verification_results.append("超时问题已验证")
                return True
        
        context.verification_results = verification_results
        return len(verification_results) > 0 or len(context.error_patterns) > 0
    
    def _extract_error_patterns(self, log_text: str) -> List[str]:
        """从日志中提取错误模式"""
        patterns = []
        
        if "OOM" in log_text or "out of memory" in log_text.lower():
            patterns.append("GPU OOM")
        if "timeout" in log_text.lower():
            patterns.append("TIMEOUT")
        if "CUDA" in log_text or "GPU" in log_text:
            patterns.append("GPU ERROR")
        if "deadlock" in log_text.lower():
            patterns.append("DEADLOCK")
        if "connection" in log_text.lower() and "fail" in log_text.lower():
            patterns.append("CONNECTION FAIL")
        if "load" in log_text.lower() and "fail" in log_text.lower():
            patterns.append("LOAD FAIL")
        
        return patterns
    
    def _extract_trace_id(self, log_text: str) -> Optional[str]:
        """从日志中提取trace ID"""
        import re
        patterns = [
            r'trace[_-]?id["\s:=]+([a-zA-Z0-9-]+)',
            r'traceId["\s:=]+([a-zA-Z0-9-]+)',
            r'request[_-]?id["\s:=]+([a-zA-Z0-9-]+)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, log_text, re.IGNORECASE)
            if match:
                return match.group(1)
        
        return None
    
    def _generate_mock_trace_id(self, error_patterns: List[str]) -> str:
        """生成模拟trace ID"""
        import uuid
        return f"trace-{uuid.uuid4().hex[:8]}"
    
    def _infer_services_from_patterns(self, patterns: List[str]) -> List[str]:
        """从错误模式推断相关服务"""
        services = []
        
        for pattern in patterns:
            if "OOM" in pattern or "GPU" in pattern:
                services.extend(["trainer", "gpu-scheduler"])
            elif "TIMEOUT" in pattern:
                services.extend(["inference-server", "data-pipeline"])
            elif "LOAD" in pattern:
                services.extend(["model-registry", "inference-server"])
        
        return list(set(services)) if services else ["trainer"]
    
    def _extract_services_from_trace(self, trace_text: str) -> List[str]:
        """从链路信息中提取服务列表"""
        services = []
        known_services = ["trainer", "inference-server", "model-registry", "gpu-scheduler", "data-pipeline"]
        
        for service in known_services:
            if service in trace_text.lower():
                services.append(service)
        
        return services if services else known_services[:2]
    
    def _create_success_result(self, context: DiagnosticContext) -> DiagnosticResult:
        """创建成功结果"""
        diagnosis = self._generate_diagnosis(context)
        
        return DiagnosticResult(
            success=True,
            diagnosis=diagnosis["diagnosis"],
            root_cause=diagnosis["root_cause"],
            affected_services=context.affected_services,
            suggestions=diagnosis["suggestions"],
            confidence=context.confidence_score,
            needs_human_review=False,
            reasoning=self._generate_reasoning(context),
            findings=context.findings,
            verification_results=context.verification_results
        )
    
    def _create_routing_result(self, context: DiagnosticContext, reason: str) -> DiagnosticResult:
        """创建需要路由的结果"""
        routing_target = self._determine_routing_target(context)
        
        return DiagnosticResult(
            success=False,
            diagnosis="需要人工介入",
            root_cause=reason,
            affected_services=context.affected_services,
            suggestions=["请专家人工诊断"],
            confidence=context.confidence_score,
            needs_human_review=True,
            reasoning=f"系统置信度不足({context.confidence_score:.2f})，自动路由给{routing_target}",
            findings=context.findings,
            verification_results=context.verification_results,
            routing_target=routing_target
        )
    
    def _create_failure_result(self, message: str) -> DiagnosticResult:
        """创建失败结果"""
        return DiagnosticResult(
            success=False,
            diagnosis="诊断失败",
            root_cause=message,
            affected_services=[],
            suggestions=["请检查系统配置"],
            confidence=0.0,
            needs_human_review=True,
            reasoning=message
        )
    
    def _determine_routing_target(self, context: DiagnosticContext) -> str:
        """确定路由目标专家"""
        if "OOM" in context.error_patterns or "GPU" in context.error_patterns:
            return "GPU调度专家"
        elif "TIMEOUT" in context.error_patterns:
            return "推理服务专家"
        elif "LOAD" in context.error_patterns:
            return "模型管理专家"
        else:
            return "值班SRE"
    
    def _generate_diagnosis(self, context: DiagnosticContext) -> Dict[str, Any]:
        """生成诊断结论"""
        patterns = context.error_patterns
        
        if "GPU OOM" in patterns:
            return {
                "diagnosis": "GPU内存溢出(OOM)故障",
                "root_cause": "训练任务申请的GPU显存超过可用显存",
                "suggestions": ["减小batch size", "启用梯度累积", "使用混合精度训练"]
            }
        elif "TIMEOUT" in patterns:
            return {
                "diagnosis": "服务超时故障",
                "root_cause": "服务响应时间超过预期阈值",
                "suggestions": ["检查服务负载", "优化处理流程", "增加资源"]
            }
        elif "DEADLOCK" in patterns:
            return {
                "diagnosis": "死锁故障",
                "root_cause": "进程间存在循环等待",
                "suggestions": ["分析锁竞争", "优化资源获取顺序"]
            }
        else:
            return {
                "diagnosis": "检测到系统异常",
                "root_cause": "根据日志和指标分析",
                "suggestions": ["进一步排查"]
            }
    
    def _generate_reasoning(self, context: DiagnosticContext) -> str:
        """生成推理过程说明"""
        reasoning_parts = []
        
        if context.error_patterns:
            reasoning_parts.append(f"检测到错误模式: {', '.join(context.error_patterns)}")
        
        if context.logs:
            reasoning_parts.append("已完成日志分析")
        
        if context.metrics:
            reasoning_parts.append("已完成指标分析")
        
        if context.verification_results:
            reasoning_parts.append("假设验证: " + "; ".join(context.verification_results))
        
        return "; ".join(reasoning_parts) if reasoning_parts else "基于多维度分析得出结论"


class DiagnosticTools:
    """诊断工具集"""
    
    def __init__(self):
        self.knowledge_base = self._init_mock_knowledge_base()
    
    def _init_mock_knowledge_base(self) -> Dict[str, str]:
        """初始化模拟知识库"""
        return {
            "gpu oom": """GPU内存溢出(OOM)故障处理指南:
1. 减小batch size
2. 启用梯度累积
3. 使用混合精度训练(FP16)
4. 检查是否存在显存泄漏
5. 考虑使用模型并行
相关服务: trainer, gpu-scheduler""",
            
            "timeout": """超时故障处理指南:
1. 检查服务负载和资源使用情况
2. 优化数据库查询
3. 增加超时配置
4. 检查网络延迟
相关服务: inference-server, data-pipeline""",
            
            "deadlock": """死锁故障处理指南:
1. 分析线程dump
2. 检查锁竞争情况
3. 优化资源获取顺序
4. 使用超时锁
相关服务: trainer, data-pipeline""",
            
            "load fail": """加载失败故障处理指南:
1. 检查文件路径和权限
2. 验证文件完整性
3. 检查磁盘空间
4. 验证配置正确性
相关服务: model-registry, inference-server"""
        }
    
    def query_logs(self, query: str) -> str:
        """查询日志"""
        query_lower = query.lower()
        
        logs_data = {
            "gpu oom": """[2024-01-15 10:23:45] [ERROR] trainer-1: CUDA out of memory. Tried to allocate 2.00 GiB (GPU 0; 16.00 GiB total capacity; 14.50 GiB already allocated; 1.20 GiB free; 14.80 GiB reserved in total by PyTorch)
[2024-01-15 10:23:45] [INFO] gpu-scheduler-1: Allocating 14.80 GiB for task-12345
[2024-01-15 10:23:46] [ERROR] trainer-1: RuntimeError: CUDA error: out of memory
trace-id: a1b2c3d4e5f6""",
            
            "timeout": """[2024-01-15 10:25:30] [WARN] inference-server-1: Request timeout after 30000ms
[2024-01-15 10:25:30] [ERROR] inference-server-1: Inference request failed: Gateway timeout
[2024-01-15 10:25:31] [INFO] metrics: p99_latency=35000ms, avg_latency=25000ms
trace-id: b2c3d4e5f6a7""",
            
            "hang": """[2024-01-15 10:30:00] [INFO] trainer-1: Starting epoch 5
[2024-01-15 10:30:15] [INFO] trainer-1: Loading batch 100/1000
[2024-01-15 10:35:00] [WARN] trainer-1: No progress for 300 seconds, possible hang detected
[2024-01-15 10:35:01] [INFO] data-pipeline-1: Data queue size: 50000
trace-id: c3d4e5f6a7b8""",
            
            "load fail": """[2024-01-15 10:40:00] [ERROR] model-registry-1: Failed to load model resnet50-v2: FileNotFoundError: /models/resnet50-v2.pth not found
[2024-01-15 10:40:01] [ERROR] inference-server-1: Model loading failed: ModelRegistryException
[2024-01-15 10:40:02] [INFO] model-registry-1: Checking model path...
trace-id: d4e5f6a7b8c9"""
        }
        
        for key, logs in logs_data.items():
            if key in query_lower:
                return logs
        
        return f"未找到与'{query}'相关的日志"
    
    def query_metrics(self, services: List[str]) -> str:
        """查询指标"""
        metrics_data = []
        
        for service in services:
            if "trainer" in service:
                metrics_data.extend([
                    "GPU utilization: 98%",
                    "GPU memory: 15.8GB/16GB",
                    "CPU utilization: 45%",
                    "Training throughput: 0 samples/sec (stalled)"
                ])
            if "gpu-scheduler" in service:
                metrics_data.extend([
                    "Available GPUs: 0/8",
                    "Pending requests: 12",
                    "GPU queue time: 300s"
                ])
            if "inference" in service:
                metrics_data.extend([
                    "P99 latency: 35000ms",
                    "Avg latency: 25000ms",
                    "Error rate: 15%",
                    "Queue depth: 100"
                ])
            if "model-registry" in service:
                metrics_data.extend([
                    "Model load failures: 5",
                    "Disk usage: 95%",
                    "Model cache hit rate: 60%"
                ])
        
        return "\n".join(metrics_data) if metrics_data else "未获取到相关指标"
    
    def query_trace(self, trace_id: str) -> str:
        """查询链路"""
        return f"""Trace ID: {trace_id}
链路追踪结果:
trainer → gpu-scheduler → model-registry → inference-server
当前状态: trainer 等待 gpu-scheduler 分配资源
耗时统计:
  - trainer: 300s
  - gpu-scheduler: 5s
  - model-registry: 2s
  - inference-server: 35s (超时)"""
    
    def query_topology(self, services: List[str]) -> str:
        """查询拓扑"""
        topology = """服务拓扑关系:
┌─────────────┐     ┌─────────────┐     ┌──────────────────┐
│   trainer   │────▶│gpu-scheduler│────▶│  model-registry  │
└─────────────┘     └─────────────┘     └──────────────────┘
                           │                     │
                           ▼                     ▼
                    ┌─────────────┐     ┌──────────────────┐
                    │data-pipeline│     │ inference-server │
                    └─────────────┘     └──────────────────┘"""
        
        if services:
            topology += f"\n\n受影响服务: {', '.join(services)}"
        
        return topology
    
    def query_knowledge(self, query: str) -> str:
        """查询知识库"""
        query_lower = query.lower()
        
        for key, content in self.knowledge_base.items():
            if key in query_lower:
                return content
        
        return "未找到匹配的知识库内容"


orchestrator_engine = None

def get_orchestrator() -> OrchestratorEngine:
    """获取编排引擎实例"""
    global orchestrator_engine
    if orchestrator_engine is None:
        tools = DiagnosticTools()
        orchestrator_engine = OrchestratorEngine(tools)
    return orchestrator_engine
