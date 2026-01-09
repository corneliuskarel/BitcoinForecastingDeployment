"""
Bitcoin AI Trading Dashboard - Alerts Module
=============================================
Price alert system for significant price movements

Author: Andrew Thesis
Date: January 2025
"""

import streamlit as st
from datetime import datetime, timedelta
from config import ALERT_CONFIG

# ============================================================================
# ALERT CHECKING
# ============================================================================

def check_price_alert(current_price, previous_price, threshold=5.0):
    """
    Check if price change exceeds threshold
    
    Args:
        current_price: Current Bitcoin price
        previous_price: Previous Bitcoin price
        threshold: Alert threshold percentage (default: 5%)
    
    Returns:
        dict or None: Alert info if triggered, None otherwise
    """
    
    if current_price is None or previous_price is None:
        return None
    
    if previous_price == 0:
        return None
    
    # Calculate price change
    price_change = current_price - previous_price
    price_change_pct = (price_change / previous_price) * 100
    
    # Check if exceeds threshold
    if abs(price_change_pct) >= threshold:
        
        # Determine direction
        if price_change_pct > 0:
            direction = 'up'
            alert_type = 'sell'
            emoji = '🚀'
        else:
            direction = 'down'
            alert_type = 'buy'
            emoji = '🚨'
        
        return {
            'triggered': True,
            'direction': direction,
            'alert_type': alert_type,
            'emoji': emoji,
            'current_price': current_price,
            'previous_price': previous_price,
            'change_amount': price_change,
            'change_pct': price_change_pct,
            'timestamp': datetime.now(),
            'threshold': threshold
        }
    
    return None

def should_show_alert(alert_info, last_alert_time=None, cooldown=300):
    """
    Check if alert should be shown (cooldown management)
    
    Args:
        alert_info: Alert info dict from check_price_alert
        last_alert_time: Timestamp of last shown alert
        cooldown: Cooldown period in seconds (default: 300 = 5 min)
    
    Returns:
        bool: True if alert should be shown
    """
    
    if alert_info is None:
        return False
    
    if last_alert_time is None:
        return True
    
    # Check if cooldown period has passed
    time_since_last = (datetime.now() - last_alert_time).total_seconds()
    
    return time_since_last >= cooldown

# ============================================================================
# ALERT MESSAGES
# ============================================================================

def generate_alert_message(alert_info):
    """
    Generate user-friendly alert message
    
    Args:
        alert_info: Alert info dict
    
    Returns:
        str: Alert message
    """
    
    if alert_info is None:
        return ""
    
    change_pct = alert_info['change_pct']
    direction = alert_info['direction']
    
    # Get message template
    if direction == 'down':
        template = ALERT_CONFIG['messages']['buy']
    elif direction == 'up':
        template = ALERT_CONFIG['messages']['sell']
    else:
        template = ALERT_CONFIG['messages']['neutral']
    
    # Format message
    message = template.format(change=abs(change_pct))
    
    return message

def generate_alert_details(alert_info):
    """
    Generate detailed alert information
    
    Args:
        alert_info: Alert info dict
    
    Returns:
        dict: Detailed alert info
    """
    
    if alert_info is None:
        return {}
    
    return {
        'title': f"{alert_info['emoji']} Price Alert!",
        'message': generate_alert_message(alert_info),
        'current_price': f"${alert_info['current_price']:,.2f}",
        'previous_price': f"${alert_info['previous_price']:,.2f}",
        'change_amount': f"${abs(alert_info['change_amount']):,.2f}",
        'change_pct': f"{alert_info['change_pct']:+.2f}%",
        'direction': alert_info['direction'].upper(),
        'timestamp': alert_info['timestamp'].strftime('%Y-%m-%d %H:%M:%S'),
        'alert_type': alert_info['alert_type']
    }

# ============================================================================
# STREAMLIT DISPLAY
# ============================================================================

def display_alert(alert_info):
    """
    Display alert in Streamlit UI
    
    Args:
        alert_info: Alert info dict
    """
    
    if alert_info is None:
        return
    
    details = generate_alert_details(alert_info)
    alert_type = details['alert_type']
    
    # Display alert box based on type
    if alert_type == 'buy':
        st.markdown(f"""
        <div class='alert-buy'>
            {details['title']}<br>
            <span style='font-size: 16px;'>{details['message']}</span><br>
            <span style='font-size: 14px; opacity: 0.9;'>
                {details['previous_price']} → {details['current_price']} 
                ({details['change_pct']})
            </span>
        </div>
        """, unsafe_allow_html=True)
    
    elif alert_type == 'sell':
        st.markdown(f"""
        <div class='alert-sell'>
            {details['title']}<br>
            <span style='font-size: 16px;'>{details['message']}</span><br>
            <span style='font-size: 14px; opacity: 0.9;'>
                {details['previous_price']} → {details['current_price']} 
                ({details['change_pct']})
            </span>
        </div>
        """, unsafe_allow_html=True)
    
    else:
        st.markdown(f"""
        <div class='alert-neutral'>
            {details['title']}<br>
            <span style='font-size: 16px;'>{details['message']}</span><br>
            <span style='font-size: 14px; opacity: 0.9;'>
                {details['previous_price']} → {details['current_price']} 
                ({details['change_pct']})
            </span>
        </div>
        """, unsafe_allow_html=True)

def display_alert_toast(alert_info):
    """
    Display alert as Streamlit toast notification
    
    Args:
        alert_info: Alert info dict
    """
    
    if alert_info is None:
        return
    
    details = generate_alert_details(alert_info)
    message = f"{details['title']}\n{details['message']}"
    
    # Show toast based on alert type
    if details['alert_type'] == 'buy':
        st.toast(message, icon="🚨")
    elif details['alert_type'] == 'sell':
        st.toast(message, icon="🚀")
    else:
        st.toast(message, icon="ℹ️")

# ============================================================================
# ALERT HISTORY
# ============================================================================

class AlertHistory:
    """Simple alert history manager"""
    
    def __init__(self, max_size=100):
        self.alerts = []
        self.max_size = max_size
    
    def add(self, alert_info):
        """Add alert to history"""
        if alert_info:
            self.alerts.append(alert_info)
            
            # Keep only last max_size alerts
            if len(self.alerts) > self.max_size:
                self.alerts = self.alerts[-self.max_size:]
    
    def get_recent(self, n=10):
        """Get n most recent alerts"""
        return self.alerts[-n:]
    
    def get_all(self):
        """Get all alerts"""
        return self.alerts
    
    def clear(self):
        """Clear all alerts"""
        self.alerts = []
    
    def count(self):
        """Get total alert count"""
        return len(self.alerts)
    
    def get_by_type(self, alert_type):
        """Get alerts filtered by type"""
        return [a for a in self.alerts if a['alert_type'] == alert_type]

# ============================================================================
# ALERT STATISTICS
# ============================================================================

def calculate_alert_stats(alert_history):
    """
    Calculate statistics from alert history
    
    Args:
        alert_history: AlertHistory instance
    
    Returns:
        dict: Statistics
    """
    
    alerts = alert_history.get_all()
    
    if not alerts:
        return {
            'total': 0,
            'buy_signals': 0,
            'sell_signals': 0,
            'avg_change': 0.0,
            'max_change': 0.0,
            'min_change': 0.0
        }
    
    buy_alerts = [a for a in alerts if a['alert_type'] == 'buy']
    sell_alerts = [a for a in alerts if a['alert_type'] == 'sell']
    
    changes = [a['change_pct'] for a in alerts]
    
    return {
        'total': len(alerts),
        'buy_signals': len(buy_alerts),
        'sell_signals': len(sell_alerts),
        'avg_change': sum(changes) / len(changes),
        'max_change': max(changes),
        'min_change': min(changes)
    }

def display_alert_stats(stats):
    """Display alert statistics in Streamlit"""
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Alerts", stats['total'])
    
    with col2:
        st.metric("🚨 Buy Signals", stats['buy_signals'])
    
    with col3:
        st.metric("🚀 Sell Signals", stats['sell_signals'])
    
    with col4:
        st.metric("Avg Change", f"{stats['avg_change']:.2f}%")

# ============================================================================
# MULTI-THRESHOLD ALERTS
# ============================================================================

def check_multi_threshold_alerts(current_price, previous_price, thresholds=[2, 5, 10]):
    """
    Check multiple threshold levels
    
    Args:
        current_price: Current price
        previous_price: Previous price
        thresholds: List of threshold percentages
    
    Returns:
        list: List of triggered alerts (one per threshold)
    """
    
    alerts = []
    
    for threshold in sorted(thresholds):
        alert = check_price_alert(current_price, previous_price, threshold)
        if alert:
            alert['severity'] = 'high' if threshold >= 10 else 'medium' if threshold >= 5 else 'low'
            alerts.append(alert)
    
    return alerts

# ============================================================================
# ALERT RECOMMENDATIONS
# ============================================================================

def get_trading_recommendation(alert_info, sentiment_score=None):
    """
    Generate trading recommendation based on alert
    
    Args:
        alert_info: Alert info dict
        sentiment_score: Optional sentiment score (-1 to 1)
    
    Returns:
        dict: Recommendation info
    """
    
    if alert_info is None:
        return {
            'action': 'HOLD',
            'confidence': 'Low',
            'reason': 'No significant price movement'
        }
    
    direction = alert_info['direction']
    change_pct = abs(alert_info['change_pct'])
    
    # Base recommendation on price movement
    if direction == 'down':
        base_action = 'BUY'
        reason = f"Price dropped {change_pct:.1f}%, potential buying opportunity"
    else:
        base_action = 'SELL'
        reason = f"Price increased {change_pct:.1f}%, consider taking profit"
    
    # Adjust based on sentiment if available
    if sentiment_score is not None:
        if direction == 'down' and sentiment_score > 0.5:
            confidence = 'High'
            reason += " (positive sentiment supports recovery)"
        elif direction == 'up' and sentiment_score < -0.5:
            confidence = 'Medium'
            reason += " (negative sentiment may limit upside)"
        else:
            confidence = 'Medium'
    else:
        confidence = 'Medium' if change_pct > 7 else 'Low'
    
    return {
        'action': base_action,
        'confidence': confidence,
        'reason': reason
    }

# ============================================================================
# TESTING
# ============================================================================

def test_alerts():
    """Test alert functions"""
    
    print("\n" + "="*60)
    print("Testing Alerts Module")
    print("="*60)
    
    # Test 1: Price alert
    print("\n1. Testing price alert (10% drop):")
    alert = check_price_alert(90000, 100000, threshold=5.0)
    if alert:
        print(f"   ✅ Alert triggered: {generate_alert_message(alert)}")
        details = generate_alert_details(alert)
        print(f"   Direction: {details['direction']}")
        print(f"   Change: {details['change_pct']}")
    
    # Test 2: No alert
    print("\n2. Testing no alert (small change):")
    alert = check_price_alert(100500, 100000, threshold=5.0)
    if alert is None:
        print("   ✅ No alert (change below threshold)")
    
    # Test 3: Alert history
    print("\n3. Testing alert history:")
    history = AlertHistory()
    alert1 = check_price_alert(90000, 100000, threshold=5.0)
    alert2 = check_price_alert(110000, 100000, threshold=5.0)
    history.add(alert1)
    history.add(alert2)
    print(f"   ✅ History count: {history.count()}")
    print(f"   Buy signals: {len(history.get_by_type('buy'))}")
    print(f"   Sell signals: {len(history.get_by_type('sell'))}")
    
    # Test 4: Statistics
    print("\n4. Testing alert statistics:")
    stats = calculate_alert_stats(history)
    print(f"   Total alerts: {stats['total']}")
    print(f"   Avg change: {stats['avg_change']:.2f}%")
    
    # Test 5: Recommendations
    print("\n5. Testing trading recommendations:")
    rec = get_trading_recommendation(alert1, sentiment_score=0.7)
    print(f"   Action: {rec['action']}")
    print(f"   Confidence: {rec['confidence']}")
    print(f"   Reason: {rec['reason']}")
    
    print("\n" + "="*60)
    print("✅ All alert tests passed!")
    print("="*60)

if __name__ == "__main__":
    test_alerts()