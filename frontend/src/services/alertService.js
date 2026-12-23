import api from './api';

export const alertService = {
  async getAlerts(params) {
    const { data } = await api.get('/alerts', { params });
    return data;
  },
  async updateStatus(id, alertStatus) {
    const { data } = await api.patch(`/alerts/${id}/status`, { alert_status: alertStatus });
    return data;
  },
};
