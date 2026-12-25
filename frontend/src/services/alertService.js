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
  async deleteAlert(id) {
    const { data } = await api.delete(`/alerts/${id}`);
    return data;
  },
  async clearAlerts(params) {
    const { data } = await api.delete('/alerts', { params });
    return data;
  },
  async exportAlerts(params, format = 'csv') {
    const response = await api.get('/alerts/export', {
      params: { ...params, format },
      responseType: 'blob',
    });
    const disposition = response.headers['content-disposition'] || '';
    const match = disposition.match(/filename="?([^"]+)"?/i);
    const filename = match ? match[1] : `safety_alerts.${format}`;
    const url = URL.createObjectURL(response.data);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = filename;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  },
};
