'use client';

import React from 'react';
import { motion } from 'framer-motion';
import {
  FileText,
  CheckCircle,
  AlertTriangle,
  Clock,
  Users,
  BarChart3,
} from 'lucide-react';
import { AppLayout } from '@/components/layout';
import { MetricCard, RecentActivityList, SystemStatus, ActiveTasks } from '@/components/dashboard';
import { useDashboardData } from '@/hooks/useDashboard';

export default function DashboardPage() {
  const { metrics, activity, health, activeTasks } = useDashboardData();

  const metricsData = metrics.data;
  const activityData = activity.data;
  const healthData = health.data;
  const tasksData = activeTasks.data;

  return (
    <AppLayout>
      <div className="space-y-6">
        {/* Page Header */}
        <motion.div
          initial={{ opacity: 0, y: -20 }}
          animate={{ opacity: 1, y: 0 }}
          className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4"
        >
          <div>
            <h1 className="text-2xl font-bold text-surface-900">Dashboard</h1>
            <p className="text-surface-500 mt-1">
              Overview of your document processing system
            </p>
          </div>
        </motion.div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <MetricCard
            title="Completed Today"
            value={metricsData?.completed_tasks_today ?? '—'}
            subtitle="Tasks since midnight UTC"
            icon={<CheckCircle className="w-6 h-6" />}
            color="success"
            loading={metrics.isLoading}
          />
          <MetricCard
            title="Failed Today"
            value={metricsData?.failed_tasks_today ?? '—'}
            subtitle="Tasks since midnight UTC"
            icon={<AlertTriangle className="w-6 h-6" />}
            color="error"
            loading={metrics.isLoading}
          />
          <MetricCard
            title="Active Tasks"
            value={metricsData?.active_tasks ?? '—'}
            subtitle="Currently processing"
            icon={<Clock className="w-6 h-6" />}
            color="info"
            loading={metrics.isLoading}
          />
          <MetricCard
            title="Queue Pending"
            value={metricsData?.pending_tasks ?? '—'}
            subtitle="Waiting in queue"
            icon={<Users className="w-6 h-6" />}
            color="primary"
            loading={metrics.isLoading}
          />
        </div>

        {/* Main Content Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Active Tasks - 2 columns */}
          <div className="lg:col-span-2">
            <ActiveTasks tasks={tasksData} loading={activeTasks.isLoading} />
          </div>

          {/* System Status - 1 column */}
          <div>
            <SystemStatus health={healthData} loading={health.isLoading} error={health.error?.message} />
          </div>
        </div>

        {/* Recent Activity */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <RecentActivityList activities={activityData} loading={activity.isLoading} />

          {/* Quick Stats Card */}
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.2 }}
            className="bg-gradient-to-br from-primary-600 to-primary-800 rounded-2xl p-6 text-white"
          >
            <h3 className="text-lg font-semibold mb-4">Quick Actions</h3>
            <div className="grid grid-cols-2 gap-4">
              <a
                href="/documents/upload"
                className="flex flex-col items-center justify-center p-4 bg-white/10 rounded-xl hover:bg-white/20 transition-colors"
              >
                <FileText className="w-8 h-8 mb-2" />
                <span className="text-sm font-medium">Upload Document</span>
              </a>
              <a
                href="/tasks"
                className="flex flex-col items-center justify-center p-4 bg-white/10 rounded-xl hover:bg-white/20 transition-colors"
              >
                <Clock className="w-8 h-8 mb-2" />
                <span className="text-sm font-medium">View Queue</span>
              </a>
              <a
                href="/documents"
                className="flex flex-col items-center justify-center p-4 bg-white/10 rounded-xl hover:bg-white/20 transition-colors"
              >
                <BarChart3 className="w-8 h-8 mb-2" />
                <span className="text-sm font-medium">Browse Results</span>
              </a>
            </div>
          </motion.div>
        </div>
      </div>
    </AppLayout>
  );
}
