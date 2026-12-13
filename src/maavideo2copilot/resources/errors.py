class ResourceError(Exception):
    """资源无法获取、校验失败或缓存不可用。消息面向用户。"""


class UnknownOperator(ResourceError):
    """游戏数据里没有这名干员。两个上游分别固定版本时，MAA 里有的新干员可能还没进游戏数据。"""
