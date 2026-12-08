import { useCallback, useEffect, useRef, useState } from 'react';
import type { PipelineState, RegistryBlock, VizFlags } from './types';

function wsUrl(): string {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}/ws/pipeline`;
}

export function usePipeline() {
  const [connected, setConnected] = useState(false);
  const [registry, setRegistry] = useState<RegistryBlock[]>([]);
  const [state, setState] = useState<PipelineState | null>(null);
  const [rttMs, setRttMs] = useState<number>(0);

  const wsRef = useRef<WebSocket | null>(null);
  const lastSendRef = useRef<number>(0);
  const pendingParamRef = useRef<Map<string, { instance_id: string; name: string; value: string | number }>>(new Map());
  const rafRef = useRef<number | null>(null);

  const sendRaw = useCallback((payload: Record<string, unknown>) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      lastSendRef.current = performance.now();
      ws.send(JSON.stringify(payload));
    }
  }, []);

  useEffect(() => {
    let alive = true;
    let reconnectTimer: number | null = null;

    const connect = () => {
      if (!alive) return;
      const ws = new WebSocket(wsUrl());
      wsRef.current = ws;

      ws.onopen = () => {
        if (alive) setConnected(true);
      };

      ws.onmessage = (evt) => {
        if (!alive) return;
        const data = JSON.parse(evt.data);
        if (lastSendRef.current > 0) {
          setRttMs(Math.round((performance.now() - lastSendRef.current) * 10) / 10);
        }
        if (data.type === 'init') {
          setRegistry(data.registry ?? []);
          setState({
            compute_ms: data.compute_ms,
            selected_block_id: data.selected_block_id,
            selected_preview: data.selected_preview ?? null,
            chain: data.chain,
            stages: data.stages,
            warnings: data.warnings ?? [],
            errors: data.errors ?? [],
          });
        } else if (data.type === 'pipeline_state') {
          setState({
            compute_ms: data.compute_ms,
            selected_block_id: data.selected_block_id,
            selected_preview: data.selected_preview ?? null,
            chain: data.chain,
            stages: data.stages,
            warnings: data.warnings ?? [],
            errors: data.errors ?? [],
          });
        }
      };

      ws.onclose = () => {
        if (!alive) return;
        setConnected(false);
        reconnectTimer = window.setTimeout(connect, 1000);
      };
    };

    connect();
    return () => {
      alive = false;
      if (reconnectTimer !== null) clearTimeout(reconnectTimer);
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      wsRef.current?.close();
    };
  }, []);

  const addBlock = useCallback((block_type: string) => {
    sendRaw({ action: 'add_block', block_type });
  }, [sendRaw]);

  const removeBlock = useCallback((instance_id: string) => {
    sendRaw({ action: 'remove_block', instance_id });
  }, [sendRaw]);

  const moveBlock = useCallback((instance_id: string, direction: 'up' | 'down') => {
    sendRaw({ action: 'move_block', instance_id, direction });
  }, [sendRaw]);

  const reorderBlock = useCallback((instance_id: string, target_index: number) => {
    sendRaw({ action: 'reorder_block', instance_id, target_index });
  }, [sendRaw]);

  const selectBlock = useCallback((instance_id: string) => {
    setState((prev) => (prev ? { ...prev, selected_block_id: instance_id } : prev));
    sendRaw({ action: 'select_block', instance_id });
  }, [sendRaw]);

  const setViz = useCallback((instance_id: string, viz_type: keyof VizFlags, enabled: boolean) => {
    sendRaw({ action: 'set_viz', instance_id, viz_type, enabled });
  }, [sendRaw]);

  // Coalesce high-frequency slider drags to 1 WebSocket message per animation frame (60 Hz)
  const setParam = useCallback((instance_id: string, name: string, value: string | number) => {
    setState((prev) => {
      if (!prev) return prev;
      return {
        ...prev,
        chain: prev.chain.map((b) =>
          b.instance_id === instance_id ? { ...b, params: { ...b.params, [name]: value } } : b
        ),
      };
    });
    pendingParamRef.current.set(`${instance_id}:${name}`, { instance_id, name, value });
    if (rafRef.current === null) {
      rafRef.current = requestAnimationFrame(() => {
        rafRef.current = null;
        for (const item of pendingParamRef.current.values()) {
          sendRaw({ action: 'set_param', ...item });
        }
        pendingParamRef.current.clear();
      });
    }
  }, [sendRaw]);

  return {
    connected,
    registry,
    state,
    rttMs,
    addBlock,
    removeBlock,
    moveBlock,
    reorderBlock,
    selectBlock,
    setViz,
    setParam,
  };
}
