'use client';

import { useEffect, useState } from 'react';
import { useRouter } from 'next/navigation';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useAuthStore } from '@/store/authStore';
import { authApi, getAccessToken } from '@/lib/api';
import type { User } from '@/types/api';

export function useAuth() {
  const queryClient = useQueryClient();
  const { user, isAuthenticated, isLoading, setUser, setLoading, logout } = useAuthStore();
  const [hasMounted, setHasMounted] = useState(false);
  const accessToken = hasMounted ? getAccessToken() : null;

  useEffect(() => {
    setHasMounted(true);
  }, []);

  // Fetch current user on mount if token exists
  const { data, error } = useQuery<User>({
    queryKey: ['auth', 'currentUser'],
    queryFn: () => authApi.getCurrentUser(),
    enabled: !!accessToken && !user,
    retry: false,
    staleTime: 5 * 60 * 1000, // 5 minutes
  });
  const isCheckingSession = !!accessToken && !user && !error;

  useEffect(() => {
    if (!hasMounted) return;
    if (!accessToken) {
      setLoading(false);
    } else if (!user && error) {
      logout();
    } else if (!user && data) {
      setUser(data);
    }
  }, [hasMounted, accessToken, user, data, error, setUser, logout, setLoading]);

  const handleLogout = async () => {
    try {
      await authApi.logout();
    } catch {
      // Ignore errors during logout
    } finally {
      logout();
      queryClient.clear();
    }
  };

  return {
    user: hasMounted ? user : null,
    isAuthenticated: hasMounted && isAuthenticated,
    isLoading: !hasMounted || isLoading || isCheckingSession,
    logout: handleLogout,
  };
}

// Hook for protected routes
export function useRequireAuth(redirectTo: string = '/login') {
  const { isAuthenticated, isLoading } = useAuth();
  const router = useRouter();

  useEffect(() => {
    if (!isLoading && !isAuthenticated) {
      router.push(redirectTo);
    }
  }, [isAuthenticated, isLoading, router, redirectTo]);

  return { isAuthenticated, isLoading };
}

// Hook to redirect if already authenticated
export function useRedirectIfAuthenticated(redirectTo: string = '/dashboard') {
  const { isAuthenticated, isLoading } = useAuth();
  const router = useRouter();

  useEffect(() => {
    if (!isLoading && isAuthenticated) {
      router.push(redirectTo);
    }
  }, [isAuthenticated, isLoading, router, redirectTo]);

  return { isAuthenticated, isLoading };
}
