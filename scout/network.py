"""Force IPv4 name resolution.

On some networks IPv6 routes to Google hang (curl -6 times out while curl -4 connects
in milliseconds). Python then stalls on the IPv6 address. Filtering getaddrinfo to
AF_INET avoids that. Set SCOUT_ALLOW_IPV6=1 to disable.
"""
import os
import socket

_original_getaddrinfo = socket.getaddrinfo


def _ipv4_only(host, port, family=0, *args, **kwargs):
    if family in (0, socket.AF_UNSPEC):
        family = socket.AF_INET
    return _original_getaddrinfo(host, port, family, *args, **kwargs)


if os.getenv("SCOUT_ALLOW_IPV6") != "1":
    socket.getaddrinfo = _ipv4_only
