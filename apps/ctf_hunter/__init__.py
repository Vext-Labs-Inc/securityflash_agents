"""Dedicated CTF hunter stack modules."""

__all__ = ["CTFHunterSwarmManager"]


def __getattr__(name):
    if name == "CTFHunterSwarmManager":
        from apps.ctf_hunter.swarm_manager import CTFHunterSwarmManager

        return CTFHunterSwarmManager
    raise AttributeError(name)
