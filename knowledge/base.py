import os
import json
import logging
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from datetime import datetime

from config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class KnowledgeEntry:
    """知识库条目"""
    id: str
    title: str
    content: str
    category: str
    tags: List[str]
    related_services: List[str]
    created_at: str
    updated_at: str


class KnowledgeBase:
    """
    动态知识库
    存储故障排查知识、历史工单数据、代码文档
    """
    
    def __init__(self):
        self.entries: Dict[str, KnowledgeEntry] = {}
        self._init_default_knowledge()
    
    def _init_default_knowledge(self):
        """初始化默认知识库"""
        self.add_entry(KnowledgeEntry(
            id="KB-001",
            title="GPU内存溢出(OOM)故障处理",
            content="""GPU内存溢出(OOM)故障处理指南:

故障描述:
训练过程中出现 "CUDA out of memory" 错误

根因分析:
1. batch size过大，超出GPU显存容量
2. 模型参数量过大
3. 存在显存泄漏
4. 多个进程共享GPU显存

解决方案:
1. 减小batch size
2. 启用梯度累积(gradient accumulation)
3. 使用混合精度训练(FP16/BF16)
4. 使用模型并行或流水线并行
5. 检查并修复显存泄漏
6. 清理不必要的缓存

相关服务: trainer, gpu-scheduler
相关指标: GPU memory used, GPU memory total, OOM count""",
            category="故障排查",
            tags=["GPU", "OOM", "显存", "训练"],
            related_services=["trainer", "gpu-scheduler"],
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat()
        ))
        
        self.add_entry(KnowledgeEntry(
            id="KB-002",
            title="训练任务卡死故障处理",
            content="""训练任务卡死故障处理指南:

故障描述:
训练进程无响应，GPU利用率为0或长时间无进度

根因分析:
1. 数据加载器死锁
2. 进程间通信阻塞
3. 分布式训练同步问题
4. GPU计算卡死

解决方案:
1. 检查数据加载器配置，增加num_workers
2. 设置数据加载超时
3. 检查NCCL配置
4. 监控GPU利用率
5. 获取进程dump分析

相关服务: trainer, data-pipeline
相关指标: GPU utilization, data queue size, step time""",
            category="故障排查",
            tags=["训练", "卡死", "hang", " deadlock"],
            related_services=["trainer", "data-pipeline"],
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat()
        ))
        
        self.add_entry(KnowledgeEntry(
            id="KB-003",
            title="推理延迟过高故障处理",
            content="""推理延迟过高故障处理指南:

故障描述:
推理请求响应时间超过预期阈值(P99 > 阈值)

根因分析:
1. GPU资源不足
2. 模型未正确加载到GPU
3. 批处理效率低
4. 模型计算图优化不足

解决方案:
1. 检查GPU利用率，优化资源分配
2. 确保模型在GPU上运行
3. 启用动态批处理
4. 使用模型量化(Int8/TF32)
5. 启用CUDA graphs优化

相关服务: inference-server, gpu-scheduler
相关指标: P99 latency, avg latency, GPU utilization, batch size""",
            category="故障排查",
            tags=["推理", "延迟", "inference", "latency"],
            related_services=["inference-server", "gpu-scheduler"],
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat()
        ))
        
        self.add_entry(KnowledgeEntry(
            id="KB-004",
            title="模型加载失败故障处理",
            content="""模型加载失败故障处理指南:

故障描述:
模型文件无法加载，出现FileNotFoundError或版本不兼容错误

根因分析:
1. 模型文件路径错误
2. 模型文件损坏
3. 模型版本不兼容
4. 磁盘空间不足

解决方案:
1. 检查模型文件路径配置
2. 验证模型文件完整性(MD5)
3. 检查模型版本要求
4. 清理磁盘空间
5. 重新下载/上传模型

相关服务: model-registry, inference-server
相关指标: model load failures, disk usage, model cache hit rate""",
            category="故障排查",
            tags=["模型", "加载", "失败", "model"],
            related_services=["model-registry", "inference-server"],
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat()
        ))
        
        self.add_entry(KnowledgeEntry(
            id="KB-005",
            title="数据管道阻塞故障处理",
            content="""数据管道阻塞故障处理指南:

故障描述:
数据处理流程中断，队列积压严重

根因分析:
1. 数据源连接断开
2. 数据处理worker异常
3. 数据格式异常
4. 内存不足导致处理缓慢

解决方案:
1. 检查数据源连接状态
2. 重启异常worker
3. 添加数据校验
4. 增加处理资源
5. 启用背压机制

相关服务: data-pipeline
相关指标: queue size, processing rate, worker status""",
            category="故障排查",
            tags=["数据", "管道", "阻塞", "pipeline"],
            related_services=["data-pipeline"],
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat()
        ))
        
        self.add_entry(KnowledgeEntry(
            id="KB-006",
            title="诊断方法论",
            content="""故障诊断最佳实践:

1. 信息收集
   - 收集用户报告的错误信息
   - 获取相关日志
   - 查看系统指标
   - 了解故障发生时间点

2. 初步分析
   - 识别错误类型(OOM/Timeout/Error)
   - 确定受影响的服务
   - 分析错误模式

3. 工具验证
   - 调用日志查询工具
   - 调用指标查询工具
   - 调用链路追踪工具

4. 根因定位
   - 根据知识库匹配
   - 结合多维度信息分析

5. 解决方案
   - 提供具体解决建议
   - 评估影响范围

6. 预防措施
   - 记录排查过程
   - 更新知识库
   - 建议监控告警""",
            category="方法论",
            tags=["诊断", "方法", "最佳实践"],
            related_services=[],
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat()
        ))
        
        logger.info(f"知识库初始化完成，共 {len(self.entries)} 条知识")
    
    def add_entry(self, entry: KnowledgeEntry):
        """添加知识条目"""
        self.entries[entry.id] = entry
        logger.info(f"添加知识条目: {entry.id} - {entry.title}")
    
    def search(self, query: str, top_k: int = 3) -> List[KnowledgeEntry]:
        """
        搜索知识库
        
        Args:
            query: 搜索关键词
            top_k: 返回前k条结果
            
        Returns:
            匹配的知识条目列表
        """
        query_lower = query.lower()
        results = []
        
        for entry in self.entries.values():
            score = 0
            
            if query_lower in entry.title.lower():
                score += 10
            
            if query_lower in entry.content.lower():
                score += 5
            
            for tag in entry.tags:
                if query_lower in tag.lower():
                    score += 3
            
            for service in entry.related_services:
                if query_lower in service.lower():
                    score += 2
            
            if score > 0:
                results.append((score, entry))
        
        results.sort(key=lambda x: x[0], reverse=True)
        
        logger.info(f"知识库搜索: '{query}', 找到 {len(results)} 条结果")
        
        return [entry for _, entry in results[:top_k]]
    
    def get_by_category(self, category: str) -> List[KnowledgeEntry]:
        """按类别获取知识"""
        return [e for e in self.entries.values() if e.category == category]
    
    def get_by_service(self, service: str) -> List[KnowledgeEntry]:
        """按服务获取知识"""
        return [e for e in self.entries.values() if service in e.related_services]
    
    def get_all(self) -> List[KnowledgeEntry]:
        """获取所有知识"""
        return list(self.entries.values())


knowledge_base = KnowledgeBase()
