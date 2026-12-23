import api from './api';

export const dashboardService = {
  async getStatistics() {
    const { data } = await api.get('/dashboard/statistics');
    return data;
  },
  async getRecentActivity(limit = 8) {
    const { data } = await api.get('/dashboard/recent-activity', { params: { limit } });
    return data;
  },
};
