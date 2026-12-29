'use client';

import { useQuery } from '@tanstack/react-query';
import { dashboardApi, healthApi, tasksApi, queueApi } from '@/lib/api';
import { useAuthStore } from '@/store/authStore';
import type { DashboardMetrics, RecentActivity, TaskStatusResponse, QueueStats } from '@/types/api';

// Dashboard Metrics Hook
export function useDashboardMetrics() {
  const userId = useAuthStore((state) => state.user?.user_id);
  return useQuery<DashboardMetrics>({
    queryKey: ['dashboard', 'metrics', userId],
    queryFn: () => dashboardApi.getMetrics(),
    enabled: !!userId,
    staleTime: 0,
    refetchInterval: 5000,
  });
}

// Recent Activity Hook
export function useRecentActivity(limit: number = 10) {
  const userId = useAuthStore((state) => state.user?.user_id);
  return useQuery<RecentActivity[]>({
    queryKey: ['dashboard', 'activity', userId, limit],
    queryFn: () => dashboardApi.getActivity(limit),
    enabled: !!userId,
    staleTime: 0,
    refetchInterval: 5000,
  });
}

// Health Status Hook
export function useHealthStatus(refetchInterval = 60000) {
  const userId = useAuthStore((state) => state.user?.user_id);
  const includeDetails = useAuthStore((state) => state.user?.permissions?.includes('system:metrics') ?? false);
  return useQuery({
    queryKey: ['health', userId, includeDetails],
    queryFn: () => healthApi.overview(includeDetails),
    enabled: !!userId,
    refetchInterval,
  });
}

// Active Tasks Hook
export function useActiveTasks() {
  const userId = useAuthStore((state) => state.user?.user_id);
  return useQuery<TaskStatusResponse[]>({
    queryKey: ['tasks', 'active', userId],
    queryFn: () => tasksApi.listActive(),
    enabled: !!userId,
    staleTime: 0,
    refetchInterval: 5000,
  });
}

export function useTaskHistory() {
  const userId = useAuthStore((state) => state.user?.user_id);
  return useQuery<TaskStatusResponse[]>({
    queryKey: ['tasks', 'history', userId],
    queryFn: () => tasksApi.list(),
    enabled: !!userId,
    staleTime: 0,
    refetchInterval: 5000,
  });
}

// Queue Stats Hook
export function useQueueStats() {
  return useQuery<QueueStats[]>({
    queryKey: ['queue', 'stats'],
    queryFn: () => queueApi.getStats(),
    refetchInterval: 10000, // Refresh every 10 seconds
  });
}

// Combined Dashboard Data Hook
export function useDashboardData() {
  const metrics = useDashboardMetrics();
  const activity = useRecentActivity();
  const health = useHealthStatus();
  const activeTasks = useActiveTasks();
  const queueStats = useQueueStats();

  return {
    metrics,
    activity,
    health,
    activeTasks,
    queueStats,
    isLoading: metrics.isLoading || activity.isLoading || health.isLoading,
    isError: metrics.isError || activity.isError || health.isError,
  };
}
